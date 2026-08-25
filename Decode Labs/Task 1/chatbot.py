responses = {
    "hello": "Hi there! How can I help you today?",
    "hi": "Hello! What can I do for you?",
    "how are you?": "I'm just a program, but I'm running smoothly! How about you?",
    "what is your name?": "I'm ChatBot, your friendly rule-based assistant.",
    "what can you do?": "I can respond to a few simple commands. Try 'hello' or 'help'!",
    "help": "Available commands: hello, how are you, what is your name, what can you do, bye.",
    "bye": "Goodbye! Have a great day!",
}

EXIT_COMMANDS = {"bye", "exit", "quit"}


def sanitize(raw_input: str) -> str:
    """Normalize user input: lowercase + strip whitespace."""
    return raw_input.lower().strip()


def get_response(user_input: str) -> str:
    """Look up the response, falling back to a default if no match is found."""
    return responses.get(user_input, "I do not understand. Type 'help' to see what I can do.")


def run_chatbot():
    print("ChatBot: Hello! Type 'bye' or 'exit' to end our conversation.")
    while True:
        raw = input("You: ")
        clean = sanitize(raw)

        if clean in EXIT_COMMANDS:
            print("ChatBot:", responses.get("bye", "Goodbye!"))
            break

        reply = get_response(clean)
        print("ChatBot:", reply)


if __name__ == "__main__":
    run_chatbot()
