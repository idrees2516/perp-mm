//! Minimal JSON parser + writer (zero-dependency, allocation-light).
//!
//! Round-trips the subset the venue APIs emit: objects (order
//! preserved), arrays, strings with full escape handling (incl.
//! `\uXXXX` surrogate pairs), numbers as f64, booleans, null.

/// A JSON value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Value>),
    Obj(Vec<(String, Value)>),
}

impl Value {
    // ---- constructors (for building request bodies) ----

    pub fn str(s: impl Into<String>) -> Value {
        Value::Str(s.into())
    }
    pub fn num(x: f64) -> Value {
        Value::Num(x)
    }
    pub fn int(x: i64) -> Value {
        Value::Num(x as f64)
    }
    pub fn uint(x: u64) -> Value {
        Value::Num(x as f64)
    }
    pub fn bool(b: bool) -> Value {
        Value::Bool(b)
    }
    pub fn obj(pairs: Vec<(&str, Value)>) -> Value {
        Value::Obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }
    pub fn arr(items: Vec<Value>) -> Value {
        Value::Arr(items)
    }

    // ---- accessors ----

    /// Object field lookup.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Array element by index.
    pub fn idx(&self, i: usize) -> Option<&Value> {
        match self {
            Value::Arr(v) => v.get(i),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Num(x) => Some(*x),
            // Derive returns numbers as strings ("0.1")
            Value::Str(s) => s.parse().ok(),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Num(x) if x.fract() == 0.0 && x.abs() < 9.0e15 => Some(*x as i64),
            Value::Str(s) => s.parse().ok(),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        self.as_i64().map(|x| x.max(0) as u64)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(v) => Some(v),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// Compact serialization.
    pub fn to_json(&self) -> String {
        let mut s = String::new();
        self.write(&mut s);
        s
    }

    fn write(&self, out: &mut String) {
        match self {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => {
                out.push_str(if *b { "true" } else { "false" });
            }
            Value::Num(x) => {
                if x.fract() == 0.0 && x.abs() < 1.0e15 {
                    use std::fmt::Write as _;
                    let _ = write!(out, "{}", *x as i64);
                } else {
                    use std::fmt::Write as _;
                    let _ = write!(out, "{x}");
                }
            }
            Value::Str(s) => write_escaped(s, out),
            Value::Arr(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write(out);
                }
                out.push(']');
            }
            Value::Obj(pairs) => {
                out.push('{');
                for (i, (k, v)) in pairs.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped(k, out);
                    out.push(':');
                    v.write(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parse a JSON document (must consume the whole input).
pub fn parse(s: &str) -> Result<Value, String> {
    let mut p = Parser { b: s.as_bytes(), i: 0 };
    p.ws();
    let v = p.value()?;
    p.ws();
    if p.i != p.b.len() {
        return Err(format!("trailing bytes at offset {}", p.i));
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while matches!(self.b.get(self.i), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn value(&mut self) -> Result<Value, String> {
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Value::Str(self.string()?)),
            Some(b't') => self.lit("true", Value::Bool(true)),
            Some(b'f') => self.lit("false", Value::Bool(false)),
            Some(b'n') => self.lit("null", Value::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            Some(c) => Err(format!("unexpected byte '{c}' at {}", self.i)),
            None => Err("unexpected end of input".into()),
        }
    }

    fn lit(&mut self, word: &str, v: Value) -> Result<Value, String> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            Err(format!("expected '{word}' at {}", self.i))
        }
    }

    fn object(&mut self) -> Result<Value, String> {
        self.i += 1; // '{'
        let mut pairs = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Value::Obj(pairs));
        }
        loop {
            self.ws();
            let key = self.string()?;
            self.ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.i));
            }
            self.i += 1;
            self.ws();
            let val = self.value()?;
            pairs.push((key, val));
            self.ws();
            match self.peek() {
                Some(b',') => {
                    self.i += 1;
                }
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Value::Obj(pairs));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.i)),
            }
        }
    }

    fn array(&mut self) -> Result<Value, String> {
        self.i += 1; // '['
        let mut items = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Value::Arr(items));
        }
        loop {
            self.ws();
            items.push(self.value()?);
            self.ws();
            match self.peek() {
                Some(b',') => {
                    self.i += 1;
                }
                Some(b']') => {
                    self.i += 1;
                    return Ok(Value::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.i)),
            }
        }
    }

    fn string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at {}", self.i));
        }
        self.i += 1;
        let mut out = String::new();
        loop {
            match self.b.get(self.i).copied() {
                None => return Err("unterminated string".into()),
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    match self.b.get(self.i).copied() {
                        Some(b'"') => {
                            out.push('"');
                            self.i += 1;
                        }
                        Some(b'\\') => {
                            out.push('\\');
                            self.i += 1;
                        }
                        Some(b'/') => {
                            out.push('/');
                            self.i += 1;
                        }
                        Some(b'b') => {
                            out.push('\u{08}');
                            self.i += 1;
                        }
                        Some(b'f') => {
                            out.push('\u{0c}');
                            self.i += 1;
                        }
                        Some(b'n') => {
                            out.push('\n');
                            self.i += 1;
                        }
                        Some(b'r') => {
                            out.push('\r');
                            self.i += 1;
                        }
                        Some(b't') => {
                            out.push('\t');
                            self.i += 1;
                        }
                        Some(b'u') => {
                            self.i += 1;
                            let cp = self.hex4()?;
                            if (0xD800..=0xDBFF).contains(&cp) {
                                if self.b.get(self.i) == Some(&b'\\')
                                    && self.b.get(self.i + 1) == Some(&b'u')
                                {
                                    self.i += 2;
                                    let low = self.hex4()?;
                                    if (0xDC00..=0xDFFF).contains(&low) {
                                        let c = 0x10000
                                            + ((cp - 0xD800) << 10)
                                            + (low - 0xDC00);
                                        out.push(
                                            char::from_u32(c)
                                                .ok_or("bad surrogate pair")?,
                                        );
                                    } else {
                                        out.push('\u{FFFD}');
                                    }
                                } else {
                                    out.push('\u{FFFD}');
                                }
                            } else if (0xDC00..=0xDFFF).contains(&cp) {
                                out.push('\u{FFFD}');
                            } else {
                                out.push(char::from_u32(cp).ok_or("bad \\u escape")?);
                            }
                        }
                        _ => return Err(format!("bad escape at {}", self.i)),
                    }
                }
                Some(c) if c < 0x20 => {
                    return Err(format!("control byte in string at {}", self.i));
                }
                Some(c) => {
                    if c < 0x80 {
                        out.push(c as char);
                        self.i += 1;
                    } else {
                        // copy the full UTF-8 sequence (input is &str,
                        // so sequences are valid)
                        let start = self.i;
                        let mut end = self.i + 1;
                        while end < self.b.len() && self.b[end] & 0xC0 == 0x80 {
                            end += 1;
                        }
                        let chunk = std::str::from_utf8(&self.b[start..end])
                            .map_err(|_| "invalid utf-8".to_string())?;
                        out.push_str(chunk);
                        self.i = end;
                    }
                }
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..4 {
            let c = self.b.get(self.i).copied().ok_or("truncated \\u escape")?;
            let d = (c as char).to_digit(16).ok_or("bad hex digit")?;
            v = v * 16 + d;
            self.i += 1;
        }
        Ok(v)
    }

    fn number(&mut self) -> Result<Value, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')) {
            self.i += 1;
        }
        let txt = std::str::from_utf8(&self.b[start..self.i])
            .map_err(|_| "bad number".to_string())?;
        txt.parse::<f64>()
            .map(Value::Num)
            .map_err(|e| format!("bad number '{txt}': {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_roundtrip_objects_arrays() {
        let v = parse(r#"{"a": 1, "b": [1.5, "x", null, true], "c": {"d": "e"}}"#).unwrap();
        assert_eq!(v.get("a").unwrap().as_i64(), Some(1));
        assert_eq!(v.get("b").unwrap().as_arr().map(|a| a.len()), Some(4));
        assert_eq!(v.get("c").unwrap().get("d").unwrap().as_str(), Some("e"));
        let s = v.to_json();
        let v2 = parse(&s).unwrap();
        assert_eq!(v, v2);
    }

    #[test]
    fn parse_string_escapes() {
        let v = parse(r#""line\n\u0041\ud83d\ude00\/q""#).unwrap();
        assert_eq!(v.as_str().unwrap(), "line\nA\u{1F600}/q");
    }

    #[test]
    fn parse_big_timestamps_exact() {
        let v = parse(r#"{"ts": 1795146207948}"#).unwrap();
        assert_eq!(v.get("ts").unwrap().as_i64(), Some(1_795_146_207_948));
    }

    #[test]
    fn parse_string_numbers_derive_style() {
        let v = parse(r#"{"tick_size": "0.1", "oi": "460.843"}"#).unwrap();
        assert_eq!(v.get("tick_size").unwrap().as_f64(), Some(0.1));
        assert_eq!(v.get("oi").unwrap().as_f64(), Some(460.843));
    }

    #[test]
    fn reject_trailing_garbage() {
        assert!(parse("{} trailing").is_err());
        assert!(parse("[1,2]").is_ok());
    }

    #[test]
    fn writer_compact_integers() {
        let v = Value::obj(vec![
            ("id", Value::int(42)),
            ("px", Value::num(62031.5)),
            ("name", Value::str("BTC-PERP")),
        ]);
        assert_eq!(v.to_json(), r#"{"id":42,"px":62031.5,"name":"BTC-PERP"}"#);
    }

    /// A fragment of the real captured Deribit order-book response.
    #[test]
    fn parse_real_deribit_book_fragment() {
        let raw = r#"{"jsonrpc":"2.0","result":{"bids":[[61997.0,120.0],[61996.5,30.0]],
            "asks":[[61997.5,48980.0]],"timestamp":1795146208306,
            "instrument_name":"BTC-PERPETUAL"},"id":1}"#;
        let v = parse(raw).unwrap();
        let r = v.get("result").unwrap();
        let bids = r.get("bids").unwrap().as_arr().unwrap();
        assert_eq!(bids[0].idx(0).unwrap().as_f64(), Some(61997.0));
        assert_eq!(bids[0].idx(1).unwrap().as_f64(), Some(120.0));
        assert_eq!(r.get("timestamp").unwrap().as_i64(), Some(1_795_146_208_306));
        assert_eq!(
            r.get("instrument_name").unwrap().as_str(),
            Some("BTC-PERPETUAL")
        );
    }
}
