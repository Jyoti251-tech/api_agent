from flask import Flask, request, jsonify
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
import json
import os 

Data_File= "api_agent.json"
app = Flask(__name__)

model = ChatOllama(
    model="qwen3:1.7b",
    temperature=0,
    think=False
)

system_message = SystemMessage(
    content="""
You are an expert software application development teacher.

Your job is to give a roadmap to an IT student.

Categorize the given technology into one of these categories:

1. frontend development
2. backend development
3. data analytics
4. DevOps engineer

Provide only the category and a single brief explanation.

Examples:
Java -> Backend development. Java is commonly used for backend development.
JavaScript -> Frontend development. JavaScript is widely used for building interactive web pages.
Python -> Data analytics. Python is widely used for data analysis and machine learning.
"""
)

def write_data (response):
    with open(Data_File, "w") as file:
        json.dump(response, file, indent=4)
    # if not os.path.exists(Data_File):
    #     return []

    # with open(Data_File, "r") as file:
    #         file_data = json.load(file)

    # if os.path.getsize(Data_File) == 0:
    #     return []

    # if isinstance(file_data ,dict):
    #     return[file_data]

    # if isinstance(file_data,list):
    #     return file_data
    # return []

@app.route("/roadmap", methods=["POST"])
def roadmap():
    data = request.json
    technology = data.get("technology")
    messages = [
        system_message,
        HumanMessage(content=technology)
    ]
    response = model.invoke(messages)
    write_data({"api_response":response.content})
    return jsonify({
        "technology": technology,
        "response": response.content
    }),200

if __name__ == "__main__":
    app.run(
        debug=True,
        port= 5555
    )