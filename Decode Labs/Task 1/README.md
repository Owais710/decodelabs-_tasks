# Project 1: Rule-Based AI Chatbot

A rule-based chatbot built with pure control flow.

Type `hello`, `help`, `how are you`, or similar. Type `bye`, `exit`, or
`quit` to end the conversation.

## How It Works

- **Knowledge base**: a Python dictionary maps recognized phrases to
  responses — O(1) lookup, instead of a slow, hard-to-maintain if-elif
  chain.
- **Sanitization**: user input is lowercased and stripped of whitespace
  before matching, so `"Hello"`, `" hello "`, and `"hello"` all resolve
  the same way.
- **Fallback**: `dict.get(key, default)` handles the lookup and the
  "I don't understand" fallback in a single atomic operation.
- **Exit strategy**: a `while True` loop that only breaks on a recognized
  exit command (`bye`, `exit`, `quit`).

## Example

```
ChatBot: Hello! Type 'bye' or 'exit' to end our conversation.
You: hello
ChatBot: Hi there! How can I help you today?
You: what is your name
ChatBot: I'm ChatBot, your friendly rule-based assistant.
You: bye
ChatBot: Goodbye! Have a great day!
```

