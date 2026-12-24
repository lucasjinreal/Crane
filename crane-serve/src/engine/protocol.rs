//! Special-token output protocols, translated into the text conventions the
//! response side already parses.
//!
//! Most models mark reasoning and tool calls with plain-text tags (`<think>`,
//! `<tool_call>`), which survive decoding. Inkling 2 marks them with special
//! tokens, which the decoder drops (`skip_special_tokens`):
//!
//! ```text
//! <|message_model|><|content_thinking|>…<|end_message|>
//! <|message_model|><|content_text|>…<|end_message|>
//! <|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>
//! <|content_model_end_sampling|>
//! ```
//!
//! [`ProtocolState`] rewrites that stream token by token: a thinking block
//! becomes `<think>…</think>` (for `reasoning::ReasoningSplitter`), a text
//! block its bare text, and a tool block the `<tool_call><function=…>` form
//! `tools::parse_output` reads. [`OutputProtocol::render`] applies the same
//! rewrite to a whole completion, so streamed and final text agree.

use std::collections::HashMap;
use std::fmt::Write as _;

use serde_json::Value;

/// A protocol marker token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Marker {
    /// Opens a model message; the text up to the content marker is a header
    /// (the tool name of a tool call).
    Model,
    Thinking,
    Text,
    ToolJson,
    /// Closes the current block.
    End,
    /// Ends the model's turn (the stop token).
    EndSampling,
}

/// The marker tokens of a model's protocol, by id.
#[derive(Debug, Clone)]
pub struct OutputProtocol {
    markers: HashMap<u32, Marker>,
}

impl OutputProtocol {
    /// The protocol of `tokenizer`'s model, if it speaks one: detected from
    /// the vocabulary (Inkling 2's marker tokens), so no model type needs
    /// threading through.
    pub fn for_tokenizer(tokenizer: &tokenizers::Tokenizer) -> Option<Self> {
        let id = |t: &str| tokenizer.token_to_id(t);
        let markers: HashMap<u32, Marker> = [
            ("<|message_model|>", Marker::Model),
            ("<|content_thinking|>", Marker::Thinking),
            ("<|content_text|>", Marker::Text),
            ("<|content_invoke_tool_json|>", Marker::ToolJson),
            ("<|end_message|>", Marker::End),
            ("<|content_model_end_sampling|>", Marker::EndSampling),
        ]
        .into_iter()
        .map(|(t, m)| id(t).map(|i| (i, m)))
        .collect::<Option<_>>()?;
        Some(Self { markers })
    }

    #[must_use]
    pub fn marker(&self, id: u32) -> Option<Marker> {
        self.markers.get(&id).copied()
    }

    /// The whole completion `ids`, translated (special tokens other than the
    /// markers are dropped, as the plain decode drops them).
    #[must_use]
    pub fn render(&self, ids: &[u32], tokenizer: &tokenizers::Tokenizer) -> String {
        let mut state = ProtocolState::default();
        let mut out = String::new();
        let mut segment: Vec<u32> = Vec::new();
        let flush = |segment: &mut Vec<u32>, state: &mut ProtocolState, out: &mut String| {
            if !segment.is_empty() {
                let text = tokenizer.decode(segment, true).unwrap_or_default();
                out.push_str(&state.text(&text));
                segment.clear();
            }
        };
        for &id in ids {
            match self.marker(id) {
                Some(m) => {
                    flush(&mut segment, &mut state, &mut out);
                    out.push_str(&state.marker(m));
                },
                None => segment.push(id),
            }
        }
        flush(&mut segment, &mut state, &mut out);
        out.push_str(&state.finish());
        out
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Block {
    #[default]
    None,
    Header,
    Thinking,
    Text,
    Tool,
}

/// Where one completion is in the protocol.
#[derive(Debug, Clone, Default)]
pub struct ProtocolState {
    block: Block,
    /// The current message's header (a tool call's name).
    header: String,
    /// A tool call's JSON, until its block closes.
    tool: String,
}

impl ProtocolState {
    /// Decoded text between markers; returns what to emit.
    pub fn text(&mut self, text: &str) -> String {
        match self.block {
            Block::Header => {
                self.header.push_str(text);
                String::new()
            },
            Block::Tool => {
                self.tool.push_str(text);
                String::new()
            },
            Block::None | Block::Thinking | Block::Text => text.to_string(),
        }
    }

    /// A marker; returns what to emit.
    pub fn marker(&mut self, marker: Marker) -> String {
        match marker {
            Marker::Model => {
                self.block = Block::Header;
                self.header.clear();
                String::new()
            },
            Marker::Thinking => {
                self.block = Block::Thinking;
                "<think>".to_string()
            },
            Marker::Text => {
                self.block = Block::Text;
                String::new()
            },
            Marker::ToolJson => {
                self.block = Block::Tool;
                self.tool.clear();
                String::new()
            },
            Marker::End => {
                let out = match self.block {
                    Block::Thinking => "</think>".to_string(),
                    Block::Tool => tool_call_text(self.header.trim(), &self.tool),
                    Block::None | Block::Header | Block::Text => String::new(),
                };
                self.block = Block::None;
                out
            },
            Marker::EndSampling => String::new(),
        }
    }

    /// Flush at the end of a completion: an unterminated thinking block is
    /// closed; an unterminated tool call is dropped (a truncated call must
    /// not be executed).
    pub fn finish(&mut self) -> String {
        let out = if self.block == Block::Thinking {
            "</think>".to_string()
        } else {
            String::new()
        };
        self.block = Block::None;
        out
    }
}

/// A tool call `{"name": …, "args": {…}}` as `tools::parse_output`'s
/// `<tool_call><function=NAME><parameter=KEY>VALUE</parameter>…` form:
/// strings verbatim, other values as JSON (which `parse_output` turns back
/// into JSON values). Unparseable calls pass through as text.
fn tool_call_text(header: &str, json: &str) -> String {
    let parsed: Option<(String, serde_json::Map<String, Value>)> =
        serde_json::from_str::<Value>(json).ok().and_then(|v| {
            let name = v
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or(header)
                .to_string();
            let args = match v.get("args").or_else(|| v.get("arguments")) {
                Some(Value::Object(m)) => m.clone(),
                None => serde_json::Map::new(),
                Some(_) => return None,
            };
            (!name.is_empty()).then_some((name, args))
        });
    let Some((name, args)) = parsed else {
        return json.to_string();
    };
    let mut out = format!("<tool_call>\n<function={name}>\n");
    for (key, value) in args {
        let value = match value {
            Value::String(s) => s,
            other => other.to_string(),
        };
        let _ = writeln!(out, "<parameter={key}>\n{value}\n</parameter>");
    }
    out.push_str("</function>\n</tool_call>");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(steps: &[Result<&str, Marker>]) -> String {
        let mut st = ProtocolState::default();
        let mut out = String::new();
        for s in steps {
            out.push_str(&match s {
                Ok(t) => st.text(t),
                Err(m) => st.marker(*m),
            });
        }
        out.push_str(&st.finish());
        out
    }

    #[test]
    fn thinking_then_answer() {
        use Marker::*;
        let out = run(&[
            Err(Model),
            Err(Thinking),
            Ok("17*23 = 391."),
            Err(End),
            Err(Model),
            Err(Text),
            Ok("391"),
            Err(End),
            Err(EndSampling),
        ]);
        assert_eq!(out, "<think>17*23 = 391.</think>391");
        let (reasoning, content) = crate::reasoning::split_complete("", &out);
        assert_eq!(reasoning.as_deref(), Some("17*23 = 391."));
        assert_eq!(content, "391");
    }

    #[test]
    fn tool_call_round_trips_through_the_parser() {
        use Marker::*;
        let out = run(&[
            Err(Model),
            Ok("get_weather"),
            Err(ToolJson),
            Ok(r#"{"name":"get_weather","args":{"city":"Paris","days":3,"units":{"t":"C"}}}"#),
            Err(End),
            Err(EndSampling),
        ]);
        let parsed = crate::tools::parse_output(&out);
        assert_eq!(parsed.tool_calls.len(), 1, "{out}");
        let call = &parsed.tool_calls[0];
        assert_eq!(call.function.name, "get_weather");
        let args: Value = serde_json::from_str(&call.function.arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({"city": "Paris", "days": 3, "units": {"t": "C"}})
        );
        assert!(parsed.content.is_empty());
    }

    #[test]
    fn malformed_or_truncated_calls() {
        use Marker::*;
        // Not JSON: kept as text rather than lost.
        let out = run(&[Err(Model), Ok("f"), Err(ToolJson), Ok("{oops"), Err(End)]);
        assert_eq!(out, "{oops");
        // Cut off before its end marker: dropped.
        let out = run(&[Err(Model), Ok("f"), Err(ToolJson), Ok(r#"{"name":"f""#)]);
        assert_eq!(out, "");
        // Thinking cut off: closed so the splitter still separates it.
        let out = run(&[Err(Model), Err(Thinking), Ok("hmm")]);
        assert_eq!(out, "<think>hmm</think>");
    }
}
