//! Zero-dependency RFC 8259 compliant JSON parser and deterministic serializer.
//!
//! Designed for the built-in MCP JSON-RPC 2.0 server and diagnostic reports without pulling in
//! `serde` or `serde_json`, keeping binary size minimal while enforcing full RFC 8259 string
//! escaping, UTF-16 surrogate pair decoding, strict number grammar, and nesting-depth hardening.

use std::collections::HashMap;

/// Maximum allowed container nesting depth to guard against stack-overflow DoS inputs.
const MAX_NESTING_DEPTH: usize = 128;

/// Dynamic JSON value (RFC 8259).
#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_str(&self) -> Option<&str> {
        if let Self::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        if let Self::Num(n) = self {
            Some(*n)
        } else {
            None
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        if let Self::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }

    pub fn as_array(&self) -> Option<&[JsonVal]> {
        if let Self::Arr(a) = self {
            Some(a)
        } else {
            None
        }
    }

    pub fn as_object(&self) -> Option<&HashMap<String, JsonVal>> {
        if let Self::Obj(m) = self {
            Some(m)
        } else {
            None
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        if let Self::Obj(m) = self {
            m.get(key)
        } else {
            None
        }
    }

    /// Serializes this value into compact, valid RFC 8259 JSON with deterministic sorted object keys.
    pub fn to_raw_json(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Num(n) => {
                if !n.is_finite() {
                    out.push_str("null");
                } else if *n == 0.0 {
                    out.push('0');
                } else if n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
                    out.push_str(&format!("{}", *n as i64));
                } else {
                    out.push_str(&format!("{n}"));
                }
            }
            Self::Str(s) => {
                out.push('"');
                push_escaped_json_str(out, s);
                out.push('"');
            }
            Self::Arr(a) => {
                out.push('[');
                for (idx, item) in a.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Obj(m) => {
                out.push('{');
                let keys: Vec<&String> = m.keys().collect();
                let mut ord: Vec<usize> = (0..keys.len()).collect();
                crate::parallel::sort_slice_by(&mut ord, |&a, &b| keys[a].cmp(keys[b]));
                for (idx, ki) in ord.into_iter().enumerate() {
                    let k = keys[ki];
                    if idx > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    push_escaped_json_str(out, k);
                    out.push_str("\":");
                    m[k].write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn push_escaped_json_str(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
}

/// Escapes a string for embedding inside a JSON double-quoted string literal (without outer quotes).
pub fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    push_escaped_json_str(&mut out, s);
    out
}

#[inline]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && is_json_ws(self.bytes[self.pos]) {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_root(&mut self) -> Result<JsonVal, String> {
        let val = self.parse_val()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!(
                "unexpected trailing JSON content at byte {}",
                self.pos
            ));
        }
        Ok(val)
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true").map(|_| JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false").map(|_| JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null").map(|_| JsonVal::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_num(),
            Some(b) => Err(format!(
                "unexpected JSON byte 0x{b:02x} at position {}",
                self.pos
            )),
            None => Err("unexpected end of JSON input".into()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("invalid JSON literal at byte {}", self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX unicode escape".into());
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid UTF-8 in \\uXXXX escape".to_string())?;
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid hex digits in \\u{hex}"));
        }
        self.pos += 4;
        u16::from_str_radix(hex, 16).map_err(|e| format!("bad unicode escape: {e}"))
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(format!("expected `\"` at byte {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(format!(
                    "unescaped control character 0x{b:02x} in JSON string at byte {}",
                    self.pos
                ));
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape sequence in JSON string".into());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate must be immediately followed by `\uXXXX` low surrogate
                            if self.pos + 2 > self.bytes.len()
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err("unpaired high UTF-16 surrogate in JSON string".into());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(
                                    "high surrogate followed by non-low surrogate in JSON string"
                                        .into(),
                                );
                            }
                            let cp = 0x10000u32
                                + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| "invalid surrogate scalar value".to_string())?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err("unpaired low UTF-16 surrogate in JSON string".into());
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| "invalid unicode scalar value".to_string())?;
                            out.push(ch);
                        }
                    }
                    other => {
                        return Err(format!(
                            "invalid JSON escape `\\{}` at byte {}",
                            other as char, self.pos
                        ));
                    }
                }
            } else if b < 0x80 {
                out.push(b as char);
                self.pos += 1;
            } else {
                // Multi-byte UTF-8 character (input is &str, so slice from pos is valid UTF-8)
                let rest = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                let ch = rest
                    .chars()
                    .next()
                    .ok_or_else(|| "unterminated UTF-8 char".to_string())?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".into())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let start = self.pos;

        // Optional leading minus
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }

        // Integer part: either single '0' or [1-9][0-9]*
        match self.bytes.get(self.pos) {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    return Err(format!("leading zeros not allowed in JSON number at byte {start}"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(format!("invalid JSON number at byte {start}"));
            }
        }

        // Optional fractional part: '.' followed by 1+ digits
        if self.bytes.get(self.pos) == Some(&b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(format!(
                    "expected fractional digits after `.` at byte {start}"
                ));
            }
        }

        // Optional exponent: ('e' | 'E') ('+' | '-')? [0-9]+
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(format!("expected exponent digits at byte {start}"));
            }
        }

        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid UTF-8 in JSON number".to_string())?;
        let n = s
            .parse::<f64>()
            .map_err(|e| format!("bad JSON number `{s}`: {e}"))?;
        if !n.is_finite() {
            return Err(format!("JSON number `{s}` out of f64 range"));
        }
        Ok(JsonVal::Num(n))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.depth += 1;
        if self.depth > MAX_NESTING_DEPTH {
            return Err(format!("JSON nesting depth exceeds {MAX_NESTING_DEPTH}"));
        }
        self.pos += 1; // '['
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Arr(out));
        }
        loop {
            out.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonVal::Arr(out));
                }
                _ => return Err(format!("expected `,` or `]` in array at byte {}", self.pos)),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.depth += 1;
        if self.depth > MAX_NESTING_DEPTH {
            return Err(format!("JSON nesting depth exceeds {MAX_NESTING_DEPTH}"));
        }
        self.pos += 1; // '{'
        let mut map = HashMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(format!("expected `:` in object at byte {}", self.pos));
            }
            self.pos += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(format!("expected `,` or `}}` in object at byte {}", self.pos)),
            }
        }
    }
}

/// Parses a complete RFC 8259 JSON document into a [`JsonVal`].
pub fn parse_json(s: &str) -> Result<JsonVal, String> {
    JsonParser::new(s).parse_root()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_primitives_nested_containers_and_scientific_numbers() {
        let src = r#"
        {
            "null": null,
            "bools": [true, false],
            "ints": [0, -0, 42, -9007199254740991],
            "floats": [12.34567, -0.0025, 1e10, 2.5E-4, -6.022e+23],
            "nested": { "a": [1, {"b": "ok"}], "empty_obj": {}, "empty_arr": [] }
        }"#;
        let val = parse_json(src).unwrap();
        assert_eq!(val.get("null"), Some(&JsonVal::Null));
        assert_eq!(
            val.get("bools").and_then(JsonVal::as_array),
            Some(&[JsonVal::Bool(true), JsonVal::Bool(false)][..])
        );
        let floats = val.get("floats").and_then(JsonVal::as_array).unwrap();
        assert!((floats[0].as_f64().unwrap() - 12.34567).abs() < 1e-9);
        assert!((floats[2].as_f64().unwrap() - 1e10).abs() < 1e-3);
        assert!((floats[3].as_f64().unwrap() - 2.5e-4).abs() < 1e-12);
        assert_eq!(
            val.get("nested")
                .and_then(|n| n.get("a"))
                .and_then(JsonVal::as_array)
                .unwrap()[1]
                .get("b")
                .and_then(JsonVal::as_str),
            Some("ok")
        );
    }

    #[test]
    fn parses_escapes_unicode_bmp_utf8_and_surrogate_pairs() {
        let src = r#"{
            "escapes": "\"\\\/\b\f\n\r\t",
            "bmp": "\u0041\u4e2d\u6587",
            "surrogate": "\uD83C\uDFD4\uD83D\uDE00",
            "utf8": "阿尔卑斯山脉 🏔️"
        }"#;
        let val = parse_json(src).unwrap();
        assert_eq!(
            val.get("escapes").and_then(JsonVal::as_str),
            Some("\"\\/\u{0008}\u{000C}\n\r\t")
        );
        assert_eq!(val.get("bmp").and_then(JsonVal::as_str), Some("A中文"));
        assert_eq!(val.get("surrogate").and_then(JsonVal::as_str), Some("🏔😀"));
        assert_eq!(
            val.get("utf8").and_then(JsonVal::as_str),
            Some("阿尔卑斯山脉 🏔️")
        );

        // Deterministic serialize -> parse roundtrip
        let serialized = val.to_raw_json();
        let reparsed = parse_json(&serialized).unwrap();
        assert_eq!(val, reparsed);
    }

    #[test]
    fn rejects_malformed_json_and_hardens_against_abuse() {
        let invalid_cases = [
            "",
            "   ",
            "{",
            "[1, 2,]",
            "{\"a\": 1,}",
            "{a: 1}",
            "{\"a\": 1} trailing",
            "123 456",
            "01",
            "-01",
            "+1",
            ".5",
            "1.",
            "1e",
            "1e+",
            "1e400",
            "\"unterminated",
            "\"raw\nnewline\"",
            "\"raw\tcontrol\"",
            "\"bad\\escape\"",
            "\"bad\\u123\"",
            "\"bad\\uZZZZ\"",
            "\"lone_high\\uD83D\"",
            "\"lone_high_then_ascii\\uD83Dabc\"",
            "\"high_then_bmp\\uD83D\\u0041\"",
            "\"lone_low\\uDE00\"",
            "tru",
            "fals",
            "nul",
            "NaN",
            "Infinity",
        ];
        for case in invalid_cases {
            assert!(
                parse_json(case).is_err(),
                "expected malformed JSON to fail: `{case}`"
            );
        }

        // Deep nesting DoS guard (> 128 levels)
        let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        assert!(parse_json(&deep).is_err());

        // Safe nesting depth (64 levels) succeeds
        let ok_deep = format!("{}1{}", "[".repeat(64), "]".repeat(64));
        assert!(parse_json(&ok_deep).is_ok());
    }

    #[test]
    fn serializer_is_deterministic_and_handles_special_chars() {
        let mut m = HashMap::new();
        m.insert("z".to_string(), JsonVal::Num(1.0));
        m.insert("a".to_string(), JsonVal::Str("line1\n\t\u{0008}\u{000C}\u{0001}\"".into()));
        m.insert("m".to_string(), JsonVal::Num(f64::NAN));
        let raw = JsonVal::Obj(m).to_raw_json();
        assert_eq!(raw, r#"{"a":"line1\n\t\b\f\u0001\"","m":null,"z":1}"#);
        let back = parse_json(&raw).unwrap();
        assert_eq!(back.get("m"), Some(&JsonVal::Null));
        assert_eq!(back.get("z"), Some(&JsonVal::Num(1.0)));
    }
}
