from langchain import hub
from langchain_openai import ChatOpenAI
from typing import Dict, Any
from dotenv import load_dotenv
from groq import Groq
from langchain_groq import ChatGroq

load_dotenv()
import os

# os.environ["HTTP_PROXY"] = os.environ['PROXY_URL']
# os.environ["HTTPS_PROXY"] = os.environ['PROXY_URL']


def agent(question: str, context: str) -> Dict:
    llm = ChatGroq(model="llama3-70b-8192", temperature=0.1)
    prompt = hub.pull("rlm/rag-prompt")
    chain = prompt | llm
    res = chain.invoke(input={"question": question, "context": context})

    return res.content


if __name__ == "__main__":
    question = "Who is Elon Musk?"
    context = ""
    print(agent(question=question, context=context))
