from flask import Flask, request, jsonify, render_template
from langchain.chains import ConversationChain
from langchain_community.llms.ollama import Ollama
from langchain.memory import ConversationBufferMemory

app = Flask(__name__)

# Initialize Ollama model
llm = Ollama(model="phi3")

# Setup conversation memory for chat context
memory = ConversationBufferMemory()

# Setup LangChain conversation chain with memory
conversation = ConversationChain(llm=llm, memory=memory)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json.get("message")
    if not user_input:
        return jsonify({"error": "No message provided"}), 400

    # Get response from conversation chain
    response = conversation.run(user_input)
    return jsonify({"response": response})

if __name__ == "__main__":
    app.run(debug=True)
