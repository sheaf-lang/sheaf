// Copyright (c) 2027 Damien Boureille
// Licensed under the MIT License.

//! Where the files read by builtins come from.

mod huggingface;

use crate::core::error::SheafError;
use std::path::PathBuf;

pub(crate) use huggingface::HubFile;

/// Local path of `path`. `hf://` files are downloaded first.
pub(crate) fn local_path(path: &str) -> Result<PathBuf, SheafError> {
    match HubFile::parse(path)? {
        Some(file) => Ok(file.fetch()?.0),
        None => Ok(PathBuf::from(path)),
    }
}
