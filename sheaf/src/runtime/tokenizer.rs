// Copyright (c) 2026 Damien Boureille
// Licensed under the MIT License.

//! Text tokenizers read from Hugging Face `tokenizer.json` files.
//! Encoding and decoding run in the IREE tokenizer library.

//! A `Tokenizer` is immutable once built, and frees its native
//! state when the last reference is dropped.

#![allow(non_camel_case_types)]

use crate::core::error::SheafError;
use crate::runtime::iree_ffi::{
    iree_allocator_t, iree_host_size_t, iree_status_free, iree_status_t, iree_string_view_t,
    system_allocator,
};
use crate::runtime::iree_session::status_message;
use std::ffi::c_char;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

enum iree_tokenizer_t {}
enum iree_tokenizer_vocab_t {}

type iree_tokenizer_token_id_t = i32;

#[repr(C)]
struct iree_tokenizer_token_output_t {
    capacity: iree_host_size_t,
    token_ids: *mut iree_tokenizer_token_id_t,
    token_offsets: *mut std::ffi::c_void,
    type_ids: *mut u8,
}

#[repr(C)]
struct iree_tokenizer_token_id_list_t {
    count: iree_host_size_t,
    values: *const iree_tokenizer_token_id_t,
}

#[repr(C)]
struct iree_mutable_string_view_t {
    data: *mut c_char,
    size: iree_host_size_t,
}

const ENCODE_FLAG_ADD_SPECIAL_TOKENS: u32 = 1 << 2;
const ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING: u32 = 1 << 3;
const DECODE_FLAG_SKIP_SPECIAL_TOKENS: u32 = 1 << 0;

const STATUS_CODE_MASK: usize = 0x1F;
const STATUS_RESOURCE_EXHAUSTED: usize = 8;

unsafe extern "C" {
    fn iree_tokenizer_from_huggingface_json(
        json: iree_string_view_t,
        allocator: iree_allocator_t,
        out_tokenizer: *mut *mut iree_tokenizer_t,
    ) -> iree_status_t;
    fn iree_tokenizer_free(tokenizer: *mut iree_tokenizer_t);
    fn iree_tokenizer_vocab(tokenizer: *const iree_tokenizer_t) -> *const iree_tokenizer_vocab_t;
    fn iree_tokenizer_vocab_lookup(
        vocab: *const iree_tokenizer_vocab_t,
        text: iree_string_view_t,
    ) -> i32;
    fn iree_tokenizer_vocab_capacity(vocab: *const iree_tokenizer_vocab_t) -> iree_host_size_t;
    fn iree_tokenizer_vocab_max_token_length(vocab: *const iree_tokenizer_vocab_t) -> iree_host_size_t;
    fn iree_tokenizer_max_special_token_count(tokenizer: *const iree_tokenizer_t) -> iree_host_size_t;
    fn iree_tokenizer_encode(
        tokenizer: *const iree_tokenizer_t,
        text: iree_string_view_t,
        flags: u32,
        output: iree_tokenizer_token_output_t,
        allocator: iree_allocator_t,
        out_token_count: *mut iree_host_size_t,
    ) -> iree_status_t;
    fn iree_tokenizer_decode(
        tokenizer: *const iree_tokenizer_t,
        tokens: iree_tokenizer_token_id_list_t,
        flags: u32,
        text_output: iree_mutable_string_view_t,
        allocator: iree_allocator_t,
        out_text_length: *mut iree_host_size_t,
    ) -> iree_status_t;
}

/// Options for `Tokenizer::encode`, named after their Hugging Face
/// counterparts.
#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions {
    /// Adds the tokens of the post-processor, such as BOS or EOS.
    pub add_special_tokens: bool,
    /// Treats special tokens written in the text as plain text.
    pub split_special_tokens: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self { add_special_tokens: true, split_special_tokens: false }
    }
}

pub struct Tokenizer {
    raw: NonNull<iree_tokenizer_t>,
    source: PathBuf,
    vocab_capacity: usize,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self, SheafError> {
        let json = std::fs::read_to_string(path).map_err(|error| {
            SheafError::Io(format!("load-tokenizer '{}': {error}", path.display()))
        })?;
        Self::from_json(&json, path)
    }

    /// Builds a tokenizer from the contents of a `tokenizer.json` file.
    /// `source` only names the tokenizer in messages.
    pub fn from_json(json: &str, source: &Path) -> Result<Self, SheafError> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: the JSON view outlives the call. The tokenizer owns every
        // component it parsed, so the JSON can be freed afterwards.
        let status = unsafe {
            iree_tokenizer_from_huggingface_json(
                iree_string_view_t::from_utf8(json),
                system_allocator(),
                &mut raw,
            )
        };
        check(status).map_err(|message| {
            SheafError::Io(format!("load-tokenizer '{}': {message}", source.display()))
        })?;
        let raw = NonNull::new(raw).ok_or_else(|| {
            SheafError::Io(format!("load-tokenizer '{}': no tokenizer was built", source.display()))
        })?;
        // SAFETY: the vocabulary lives as long as the tokenizer.
        let vocab_capacity = unsafe { iree_tokenizer_vocab_capacity(iree_tokenizer_vocab(raw.as_ptr())) };
        Ok(Self { raw, source: source.to_path_buf(), vocab_capacity })
    }

    pub fn source(&self) -> &Path {
        &self.source
    }

    /// One more than the largest token id.
    pub fn vocab_size(&self) -> usize {
        self.vocab_capacity
    }

    pub fn encode(&self, text: &str, options: EncodeOptions) -> Result<Vec<i32>, String> {
        // SAFETY: the tokenizer is alive for the duration of `self`.
        let specials = unsafe { iree_tokenizer_max_special_token_count(self.raw.as_ptr()) };
        // Every token but the special ones covers at least one byte of the
        // normalized text, and normalization makes a character at most 18
        // characters long (NFKD), so at most 54 bytes per input byte.
        let ceiling = text.len().saturating_add(1).saturating_mul(54).saturating_add(specials + 64);
        self.encode_within(text, options, text.len().saturating_add(specials + 16), ceiling)
    }

    /// Encodes into a buffer of `initial` tokens, doubled while IREE reports
    /// that it is full, up to `ceiling` tokens.
    fn encode_within(&self, text: &str, options: EncodeOptions, initial: usize, ceiling: usize)
        -> Result<Vec<i32>, String> {
        let mut flags = 0;
        if options.add_special_tokens {
            flags |= ENCODE_FLAG_ADD_SPECIAL_TOKENS;
        }
        if options.split_special_tokens {
            flags |= ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING;
        }
        let mut capacity = initial.clamp(1, ceiling.max(1));
        loop {
            let mut ids = zeroed::<i32>(capacity)?;
            let mut count = 0;
            let output = iree_tokenizer_token_output_t {
                capacity,
                token_ids: ids.as_mut_ptr(),
                token_offsets: std::ptr::null_mut(),
                type_ids: std::ptr::null_mut(),
            };
            // SAFETY: `ids` holds `capacity` elements and outlives the call.
            let status = unsafe {
                iree_tokenizer_encode(
                    self.raw.as_ptr(),
                    iree_string_view_t::from_utf8(text),
                    flags,
                    output,
                    system_allocator(),
                    &mut count,
                )
            };
            // Normalizers also report exhaustion, for instance on a very long
            // run of combining marks, so growing stops at the ceiling.
            if let Some(larger) = larger_capacity(status, capacity, ceiling) {
                capacity = larger;
                continue;
            }
            check(status)?;
            ids.truncate(count);
            return Ok(ids);
        }
    }

    /// Decodes token ids to text. Ids must be in the vocabulary. Bytes that
    /// do not form valid UTF-8 become U+FFFD.
    pub fn decode(&self, ids: &[i32], skip_special_tokens: bool) -> Result<String, String> {
        // SAFETY: the vocabulary lives as long as the tokenizer.
        let longest = unsafe { iree_tokenizer_vocab_max_token_length(iree_tokenizer_vocab(self.raw.as_ptr())) };
        // A token yields at most its own bytes, each possibly replaced by a
        // 3-byte U+FFFD, and one added space.
        let per_token = longest.saturating_mul(3).saturating_add(4);
        let ceiling = ids.len().saturating_mul(per_token).saturating_add(64);
        self.decode_within(ids, skip_special_tokens, ids.len().saturating_mul(8).saturating_add(64), ceiling)
    }

    /// Decodes into a buffer of `initial` bytes, doubled while IREE reports
    /// that it is full, up to `ceiling` bytes.
    fn decode_within(&self, ids: &[i32], skip_special_tokens: bool, initial: usize, ceiling: usize)
        -> Result<String, String> {
        if let Some(id) = ids.iter().find(|&&id| id < 0 || id as usize >= self.vocab_capacity) {
            return Err(format!("token id {id} is outside the vocabulary (size {})", self.vocab_capacity));
        }
        let flags = if skip_special_tokens { DECODE_FLAG_SKIP_SPECIAL_TOKENS } else { 0 };
        let mut capacity = initial.clamp(1, ceiling.max(1));
        loop {
            let mut text = zeroed::<u8>(capacity)?;
            let mut length = 0;
            let output = iree_mutable_string_view_t { data: text.as_mut_ptr().cast(), size: capacity };
            let tokens = iree_tokenizer_token_id_list_t { count: ids.len(), values: ids.as_ptr() };
            // SAFETY: `ids` and `text` outlive the call, and `text` holds
            // `capacity` bytes.
            let status = unsafe {
                iree_tokenizer_decode(self.raw.as_ptr(), tokens, flags, output, system_allocator(), &mut length)
            };
            if let Some(larger) = larger_capacity(status, capacity, ceiling) {
                capacity = larger;
                continue;
            }
            check(status)?;
            text.truncate(length);
            return Ok(match String::from_utf8(text) {
                Ok(text) => text,
                Err(error) => String::from_utf8_lossy(error.as_bytes()).into_owned(),
            });
        }
    }

    /// Id of a token written exactly as in the vocabulary, special or not.
    pub fn token_id(&self, token: &str) -> Option<i32> {
        // SAFETY: the vocabulary lives as long as the tokenizer, and the view
        // outlives the call.
        let id = unsafe {
            iree_tokenizer_vocab_lookup(iree_tokenizer_vocab(self.raw.as_ptr()), iree_string_view_t::from_utf8(token))
        };
        (id >= 0).then_some(id)
    }
}

impl Drop for Tokenizer {
    fn drop(&mut self) {
        // SAFETY: `raw` came from IREE and is freed exactly once.
        unsafe { iree_tokenizer_free(self.raw.as_ptr()) }
    }
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tokenizer({:?}, vocab {})", self.source, self.vocab_capacity)
    }
}

/// Returns the next buffer size when `status` reports a full buffer and the
/// ceiling allows a larger one. The status is freed in that case only.
fn larger_capacity(status: iree_status_t, capacity: usize, ceiling: usize) -> Option<usize> {
    if status as usize & STATUS_CODE_MASK != STATUS_RESOURCE_EXHAUSTED || capacity >= ceiling {
        return None;
    }
    // SAFETY: the status is owned here and freed once.
    unsafe { iree_status_free(status) };
    Some(capacity.saturating_mul(2).min(ceiling))
}

/// A zeroed buffer, or an error instead of an abort when memory runs out.
fn zeroed<T: Copy + Default>(len: usize) -> Result<Vec<T>, String> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len).map_err(|_| format!("cannot allocate a buffer of {len} elements"))?;
    buffer.resize(len, T::default());
    Ok(buffer)
}

/// Turns a status into its message and frees it.
fn check(status: iree_status_t) -> Result<(), String> {
    if status.is_null() {
        return Ok(());
    }
    // SAFETY: the status is owned here, formatted, then freed once.
    unsafe {
        let message = status_message(status);
        iree_status_free(status);
        Err(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer(normalizer: &str) -> Tokenizer {
        let json = format!(r###"{{
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [{{"id": 0, "content": "[UNK]", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true}}],
            "normalizer": {normalizer},
            "pre_tokenizer": {{"type": "WhitespaceSplit"}},
            "post_processor": null,
            "decoder": {{"type": "WordPiece", "prefix": "##", "cleanup": false}},
            "model": {{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {{"[UNK]": 0, "a": 1, "b": 2, "##a": 3, "##b": 4}}}}
        }}"###);
        Tokenizer::from_json(&json, Path::new("inline.json")).unwrap()
    }

    const TEXT: &str = "a b ab ba abab b a";

    #[test]
    fn buffers_grow_from_one_element() {
        let tokenizer = tokenizer("null");
        let options = EncodeOptions::default();
        let ids = tokenizer.encode(TEXT, options).unwrap();
        assert!(ids.len() > 8);
        assert_eq!(tokenizer.encode_within(TEXT, options, 1, usize::MAX).unwrap(), ids);
        let text = tokenizer.decode(&ids, false).unwrap();
        assert_eq!(text, TEXT);
        assert_eq!(tokenizer.decode_within(&ids, false, 1, usize::MAX).unwrap(), text);
    }

    #[test]
    fn growth_stops_at_the_ceiling() {
        let tokenizer = tokenizer("null");
        let error = tokenizer.encode_within(TEXT, EncodeOptions::default(), 1, 4).unwrap_err();
        assert!(error.contains("output buffer full"), "{error}");
        let ids = tokenizer.encode(TEXT, EncodeOptions::default()).unwrap();
        let error = tokenizer.decode_within(&ids, false, 1, 4).unwrap_err();
        assert!(error.contains("decode output buffer full"), "{error}");
    }

    #[test]
    fn normalizer_exhaustion_is_an_error_and_not_a_larger_buffer() {
        // NFC reports exhaustion past the stream-safe limit of combining marks,
        // whatever the size of the output buffer.
        let tokenizer = tokenizer(r#"{"type": "NFC"}"#);
        let text = format!("a{}", "\u{301}".repeat(200));
        let error = tokenizer.encode(&text, EncodeOptions::default()).unwrap_err();
        assert!(error.contains("NFC"), "{error}");
    }
}
