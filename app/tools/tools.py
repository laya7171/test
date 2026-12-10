from langchain.tools import tool

@tool
def get_data():
    return {
        "name": "ram",
        "age": 30,
        "city": "New York"
    }