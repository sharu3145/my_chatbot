import requests

print("🤖 Local Ollama Chatbot with Memory (type 'exit' to quit)")

# 🧠 conversation memory
conversation = []

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    # store user message
    conversation.append(f"User: {user_input}")

    # combine history into one prompt
    prompt = "\n".join(conversation) + "\nBot:"

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False
        }
    )

    data = response.json()
    bot_reply = data["response"]

    print("Bot:", bot_reply)

    # store bot reply
    conversation.append(f"Bot: {bot_reply}")
