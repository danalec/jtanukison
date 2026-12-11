// SPDX-License-Identifier: Apache-2.0

//! Detailed JSON error types with line/column/path diagnostics (`no_std`).
use alloc::{boxed::Box, format, string::String};
use core::fmt;
/// JSON error category for classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCategory {
    Syntax,
    Data,
    Eof,
    Io,
    Serialize,
    Deserialize,
}
/// Enhanced JSON error with line/column, category, expected/actual, and path context.
#[derive(Debug, Clone)]
pub struct JsonError {
    pub category: ErrorCategory,
    pub message: Box<str>,
    pub line: usize,
    pub column: usize,
    pub byte_offset: usize,
    pub expected: Option<Box<str>>,
    pub actual: Option<Box<str>>,
    pub path: Option<Box<str>>,
}
macro_rules! err_ctor { ($($fn_name:ident => $cat:expr),* $(,)?) => {$( pub fn $fn_name(message: impl Into<String>) -> Self { Self::new($cat, message) } )*}; }
macro_rules! err_pos_ctor { ($($fn_name:ident => $cat:expr),* $(,)?) => {$( pub fn $fn_name(message: impl Into<String>, line: usize, column: usize) -> Self { Self { line, column, ..Self::new($cat, message) } } )*}; }
macro_rules! err_at_ctor { ($($fn_name:ident => $ctor:ident),* $(,)?) => {$( pub fn $fn_name(message: impl Into<String>, path: impl Into<String>) -> Self { Self::$ctor(message).with_path(path) } )*}; }
macro_rules! err_is { ($($fn_name:ident => $cat:path),* $(,)?) => {$( pub fn $fn_name(&self) -> bool { self.category == $cat } )*}; }
impl JsonError {
    fn boxed_str(s: impl Into<String>) -> Box<str> {
        s.into().into_boxed_str()
    }
    fn new(category: ErrorCategory, message: impl Into<String>) -> Self {
        Self {
            category,
            message: Self::boxed_str(message),
            line: 0,
            column: 0,
            byte_offset: 0,
            expected: None,
            actual: None,
            path: None,
        }
    }
    err_pos_ctor!(syntax => ErrorCategory::Syntax, eof => ErrorCategory::Eof);
    pub fn syntax_expected(
        message: impl Into<String>,
        line: usize,
        column: usize,
        expected: impl Into<String>,
        actual: impl Into<String>,
    ) -> Self {
        Self {
            expected: Some(Self::boxed_str(expected)),
            actual: Some(Self::boxed_str(actual)),
            ..Self::syntax(message, line, column)
        }
    }
    err_ctor!(data => ErrorCategory::Data, serialize => ErrorCategory::Serialize, deserialize => ErrorCategory::Deserialize);
    err_at_ctor!(data_at => data, deserialize_at => deserialize);
    pub fn with_byte_offset(self, offset: usize) -> Self {
        Self {
            byte_offset: offset,
            ..self
        }
    }
    pub fn with_path(self, path: impl Into<String>) -> Self {
        Self {
            path: Some(Self::boxed_str(path)),
            ..self
        }
    }
    err_is!(is_syntax => ErrorCategory::Syntax, is_eof => ErrorCategory::Eof, is_data => ErrorCategory::Data, is_io => ErrorCategory::Io);
    pub fn position_string(&self) -> String {
        if self.line > 0 && self.column > 0 {
            format!("line {} column {}", self.line, self.column)
        } else if self.byte_offset > 0 {
            format!("byte {}", self.byte_offset)
        } else {
            String::from("unknown position")
        }
    }
    pub fn context_string(&self) -> Option<String> {
        match (&self.expected, &self.actual) {
            (Some(e), Some(a)) => Some(format!("expected {e}, found {a}")),
            (Some(e), None) => Some(format!("expected {e}")),
            (None, Some(a)) => Some(format!("found {a}")),
            (None, None) => None,
        }
    }
}
impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON error: {}", self.message)?;
        if self.line > 0 || self.byte_offset > 0 {
            write!(f, " at {}", self.position_string())?;
        }
        if let Some(ctx) = self.context_string() {
            write!(f, " ({ctx})")?;
        }
        if let Some(path) = &self.path {
            write!(f, " in path '{path}'")?;
        }
        Ok(())
    }
}
#[cfg(feature = "std")]
impl std::error::Error for JsonError {}
pub type JsonResult<T> = Result<T, JsonError>;
impl From<super::parser::JsonParseError> for JsonError {
    fn from(e: super::parser::JsonParseError) -> Self {
        Self::syntax(e.message, e.line, e.col)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;
    #[test]
    fn constructors_and_formatting() {
        let s = JsonError::syntax("Unexpected character", 10, 5);
        assert!(
            s.category == ErrorCategory::Syntax && (s.line, s.column) == (10, 5) && s.is_syntax()
        );
        assert_eq!(s.position_string(), "line 10 column 5");
        let e = JsonError::syntax_expected("Expected value", 5, 10, "value", "']'");
        assert_eq!(
            (e.expected.as_deref(), e.actual.as_deref()),
            (Some("value"), Some("']'"))
        );
        let d = JsonError::syntax_expected("Missing comma", 10, 5, "','", "'}'").to_string();
        assert!(
            d.contains("line 10 column 5") && d.contains("expected ','") && d.contains("found '}'")
        );
        let eof = JsonError::eof("Unexpected end of input", 15, 20);
        assert!(eof.category == ErrorCategory::Eof && eof.is_eof());
        let dt = JsonError::data("Invalid number");
        assert!(
            dt.category == ErrorCategory::Data
                && dt.is_data()
                && dt.position_string() == "unknown position"
        );
        assert_eq!(dt.with_byte_offset(123).position_string(), "byte 123");
        let p = JsonError::data_at("Type mismatch", "/data/items[0]/price");
        assert!(
            p.path.as_deref() == Some("/data/items[0]/price")
                && p.to_string().contains("in path '/data/items[0]/price'")
        );
    }
}
