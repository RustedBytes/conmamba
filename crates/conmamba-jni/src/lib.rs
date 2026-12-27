//! JNI bindings for [`conmamba`]: speech recognition for Ukrainian, Russian and English in
//! Android apps (or any JVM).
//!
//! This crate builds `libconmamba_jni.so`; the Java side is the `io.github.rustedbytes.conmamba`
//! package in this crate's `java/` directory (`ConMamba`, `ConMambaException`).
//! The functions here are the `native` methods of `ConMamba` and are not meant to be called
//! from Rust.
//!
//! A loaded model is a [`Transcriber`] on the heap; Java holds it as an opaque `long`
//! handle and frees it with `ConMamba.close()`. Every error and panic becomes a
//! `ConMambaException` in Java.

use std::fmt::Display;

use conmamba::{ConMamba, Device, Tokenizer, Transcriber, Transcript};
use jni::errors::ErrorPolicy;
use jni::objects::{JClass, JFloatArray, JShortArray, JString};
use jni::refs::Reference;
use jni::strings::JNIString;
use jni::sys::{jboolean, jfloat, jint, jlong};
use jni::{Env, EnvUnowned, jni_str};

/// `ConMamba.DEVICE_CPU`: Burn's flex backend.
const DEVICE_CPU: jint = 0;
/// `ConMamba.DEVICE_GPU`: wgpu (Vulkan on Android).
const DEVICE_GPU: jint = 1;

#[derive(Debug, thiserror::Error)]
enum Error {
    #[error(transparent)]
    Jni(#[from] jni::errors::Error),
    #[error(transparent)]
    Model(#[from] conmamba::Error),
    #[error("{0}")]
    Argument(String),
}

type Result<T> = std::result::Result<T, Error>;

/// Throws `io.github.rustedbytes.conmamba.ConMambaException` for an error or a panic and
/// returns the default value (`0`, `null`) to Java, which never sees it.
struct ThrowConMambaException;

const EXCEPTION_CLASS: &jni::strings::JNIStr =
    jni_str!("io/github/rustedbytes/conmamba/ConMambaException");

fn throw(env: &mut Env<'_>, message: &str) {
    if env.exception_check() {
        return; // a Java exception is already pending
    }
    if env
        .throw_new(EXCEPTION_CLASS, JNIString::from(message))
        .is_err()
        && !env.exception_check()
    {
        // The class is missing (e.g. stripped by R8): fall back to a plain RuntimeException.
        let _ = env.throw(message);
    }
}

impl<T: Default, E: Display> ErrorPolicy<T, E> for ThrowConMambaException {
    type Captures<'unowned_env_local: 'native_method, 'native_method> = ();

    fn on_error<'unowned_env_local: 'native_method, 'native_method>(
        env: &mut Env<'unowned_env_local>,
        _cap: &mut Self::Captures<'unowned_env_local, 'native_method>,
        err: E,
    ) -> jni::errors::Result<T> {
        throw(env, &err.to_string());
        Ok(T::default())
    }

    fn on_panic<'unowned_env_local: 'native_method, 'native_method>(
        env: &mut Env<'unowned_env_local>,
        _cap: &mut Self::Captures<'unowned_env_local, 'native_method>,
        payload: Box<dyn std::any::Any + Send + 'static>,
    ) -> jni::errors::Result<T> {
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("unknown panic");
        throw(env, &format!("panic in conmamba: {message}"));
        Ok(T::default())
    }
}

/// Whether this build has the backend for `kind`.
fn has_device(kind: jint) -> bool {
    (kind == DEVICE_CPU && cfg!(feature = "flex")) || (kind == DEVICE_GPU && cfg!(feature = "wgpu"))
}

fn device(kind: jint) -> Result<Device> {
    if !has_device(kind) {
        return Err(Error::Argument(match kind {
            DEVICE_CPU => "this build of libconmamba_jni has no CPU backend".into(),
            DEVICE_GPU => "this build of libconmamba_jni has no GPU backend".into(),
            _ => format!("unknown device {kind}"),
        }));
    }
    #[cfg(feature = "flex")]
    if kind == DEVICE_CPU {
        return Ok(Device::flex());
    }
    #[cfg(feature = "wgpu")]
    if kind == DEVICE_GPU {
        return Ok(Device::wgpu(Default::default()));
    }
    unreachable!("has_device accepted {kind}")
}

fn optional_string(env: &Env<'_>, s: &JString<'_>) -> Result<Option<String>> {
    if s.is_null() {
        Ok(None)
    } else {
        Ok(Some(s.try_to_string(env)?))
    }
}

/// Moves `transcriber` to the heap and returns its address as the Java handle.
#[allow(unsafe_code, reason = "handle passed to Java")]
fn into_handle(transcriber: Transcriber) -> jlong {
    Box::into_raw(Box::new(transcriber)) as jlong
}

/// The transcriber behind a handle from [`into_handle`].
///
/// The Java wrapper passes only handles it got from `nativeLoad` and has not yet freed, and
/// serialises `close()` against the other calls, so the pointer is live for the whole call.
#[allow(unsafe_code, reason = "handle passed to Java")]
fn from_handle<'a>(handle: jlong) -> Result<&'a Transcriber> {
    let ptr = handle as *const Transcriber;
    if ptr.is_null() {
        return Err(Error::Argument("the model is closed".into()));
    }
    // SAFETY: see above; the pointer came from `Box::into_raw` and is not freed yet.
    Ok(unsafe { &*ptr })
}

fn transcript_to_java<'local>(
    env: &mut Env<'local>,
    transcript: &Transcript,
    json: jboolean,
) -> Result<JString<'local>> {
    let s = if json {
        serde_json::to_string(transcript).map_err(|e| Error::Argument(e.to_string()))?
    } else {
        transcript.to_string()
    };
    Ok(env.new_string(s)?)
}

/// `long nativeLoad(String weights, String tokenizer, int device, float maxPieceSeconds)`.
///
/// `tokenizer` may be null for the bundled one; `maxPieceSeconds <= 0` feeds whole inputs.
#[allow(unsafe_code, reason = "exported JNI symbol")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_rustedbytes_conmamba_ConMamba_nativeLoad<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    weights: JString<'local>,
    tokenizer: JString<'local>,
    device_kind: jint,
    max_piece_seconds: jfloat,
) -> jlong {
    unowned_env
        .with_env(|env| -> Result<jlong> {
            let weights = optional_string(env, &weights)?
                .ok_or_else(|| Error::Argument("the weights path is null".into()))?;
            let tokenizer = match optional_string(env, &tokenizer)? {
                Some(path) => Tokenizer::from_file(path)?,
                None => Tokenizer::embedded()?,
            };
            let device = device(device_kind)?;
            let model = ConMamba::from_file(&weights, &device)?;
            let max = (max_piece_seconds > 0.0).then_some(max_piece_seconds);
            let transcriber = Transcriber::new(model, tokenizer)?.with_max_piece_seconds(max);
            Ok(into_handle(transcriber))
        })
        .resolve::<ThrowConMambaException>()
}

/// `void nativeFree(long handle)`: frees a handle from `nativeLoad`; `0` is ignored.
#[allow(unsafe_code, reason = "exported JNI symbol")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_rustedbytes_conmamba_ConMamba_nativeFree<'local>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
) {
    unowned_env
        .with_env(|_env| -> Result<()> {
            let ptr = handle as *mut Transcriber;
            if !ptr.is_null() {
                // SAFETY: the Java wrapper frees each handle from `nativeLoad` exactly once,
                // after every other call on it has returned.
                drop(unsafe { Box::from_raw(ptr) });
            }
            Ok(())
        })
        .resolve::<ThrowConMambaException>()
}

/// `String nativeTranscribeFloat(long handle, float[] samples, boolean json)`: 16 kHz mono
/// samples in `[-1, 1]`. Returns `<uk> text ...`, or the transcript as JSON.
#[allow(unsafe_code, reason = "exported JNI symbol")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_rustedbytes_conmamba_ConMamba_nativeTranscribeFloat<
    'local,
>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    samples: JFloatArray<'local>,
    json: jboolean,
) -> JString<'local> {
    unowned_env
        .with_env(|env| -> Result<JString<'local>> {
            let transcriber = from_handle(handle)?;
            if samples.is_null() {
                return Err(Error::Argument("samples is null".into()));
            }
            let mut buf = vec![0.0f32; samples.len(env)?];
            samples.get_region(env, 0, &mut buf)?;
            let transcript = transcriber.transcribe(&buf)?;
            transcript_to_java(env, &transcript, json)
        })
        .resolve::<ThrowConMambaException>()
}

/// `String nativeTranscribePcm16(long handle, short[] samples, boolean json)`: 16 kHz mono
/// signed 16-bit PCM, as `AudioRecord` delivers it with `ENCODING_PCM_16BIT`.
#[allow(unsafe_code, reason = "exported JNI symbol")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_rustedbytes_conmamba_ConMamba_nativeTranscribePcm16<
    'local,
>(
    mut unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    handle: jlong,
    samples: JShortArray<'local>,
    json: jboolean,
) -> JString<'local> {
    unowned_env
        .with_env(|env| -> Result<JString<'local>> {
            let transcriber = from_handle(handle)?;
            if samples.is_null() {
                return Err(Error::Argument("samples is null".into()));
            }
            let mut pcm = vec![0i16; samples.len(env)?];
            samples.get_region(env, 0, &mut pcm)?;
            let buf: Vec<f32> = pcm.iter().map(|&s| f32::from(s) / 32768.0).collect();
            let transcript = transcriber.transcribe(&buf)?;
            transcript_to_java(env, &transcript, json)
        })
        .resolve::<ThrowConMambaException>()
}

/// `boolean nativeHasDevice(int device)`: whether this build has the backend.
#[allow(unsafe_code, reason = "exported JNI symbol")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_io_github_rustedbytes_conmamba_ConMamba_nativeHasDevice<'local>(
    _unowned_env: EnvUnowned<'local>,
    _class: JClass<'local>,
    device_kind: jint,
) -> jboolean {
    has_device(device_kind)
}
