import os
from typing import Literal, Optional, TypedDict

from dotenv import load_dotenv
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command

load_dotenv()

# ---------- Configuration ----------
MODEL_NAME = os.getenv("MODEL_NAME", "groq:openai/gpt-oss-20b")
if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")

app = FastAPI(
    title="Customer Support AI API",
    description="Customer support API using LangChain, RAG, LangGraph and Groq.",
    version="1.0.0",
)

# ---------- Model and LangChain chains ----------
def get_model():
    return init_chat_model(MODEL_NAME)

llm = get_model()
parser = StrOutputParser()

support_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}. Respond in a {tone} tone. Do not invent company policies."),
    ("human", "{question}"),
])
support_chain = support_prompt | llm | parser


class Ticket(BaseModel):
    category: Literal["delivery", "refund", "billing", "other"]
    priority: Literal["low", "medium", "high"]
    department: str = Field(description="Team that should handle the ticket")


classify_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a support-ticket classifier. Never answer the customer's question. "
     "Classify the message. Use category 'other' for simple product questions."),
    ("human", "{text}"),
])
classifier = (
    {"text": RunnablePassthrough()}
    | classify_prompt
    | llm.with_structured_output(Ticket)
)

# ---------- Policy documents and RAG ----------
POLICIES = [
    Document(
        page_content=(
            "Refund policy. Customers may request a refund within 30 days of delivery. "
            "If an order has not arrived 10 days after the order date, the customer may "
            "choose a full refund or a free replacement. Approved refunds are paid to the "
            "original payment method within 5 to 7 business days."
        ),
        metadata={"source": "refund_policy"},
    ),
    Document(
        page_content=(
            "Delivery policy. Standard delivery takes 3 to 7 business days. Customers receive "
            "a tracking number by email when an order ships. Delivery address changes are "
            "possible only before the order ships."
        ),
        metadata={"source": "delivery_policy"},
    ),
    Document(
        page_content=(
            "Billing policy. Duplicate charges and payment disputes are handled by the billing "
            "team and must be reviewed by a human agent before any money is returned."
        ),
        metadata={"source": "billing_policy"},
    ),
]

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
policy_chunks = splitter.split_documents(POLICIES)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vector_store = InMemoryVectorStore.from_documents(policy_chunks, embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 2})


def format_docs(docs):
    return "\n\n".join(
        f"[{doc.metadata.get('source', 'policy')}] {doc.page_content}"
        for doc in docs
    )


rag_prompt = ChatPromptTemplate.from_template(
    "Answer using only the context below. If the answer is not in the context, "
    "say you do not know.\n\nContext:\n{context}\n\nQuestion: {question}"
)
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | parser
)

# ---------- Simulated order database and agent ----------
ORDERS = {
    "A1001": {"status": "shipped", "days_since_order": 12},
    "A1002": {"status": "delivered", "days_since_order": 3},
}


@tool
def get_order_status(order_id: str) -> str:
    """Look up the status of an order by its order ID."""
    order = ORDERS.get(order_id)
    return str(order) if order else "Order not found."


@tool
def search_policy(query: str) -> str:
    """Search the company policy documents for refund, delivery and billing rules."""
    return format_docs(retriever.invoke(query))


support_agent = create_agent(
    model=llm,
    tools=[get_order_status, search_policy],
    system_prompt=(
        "You are a customer support assistant. Use tools to check order data and "
        "policy before answering. Never invent policy. If unsure, say so."
    ),
)

# ---------- LangGraph workflow ----------
class SupportState(TypedDict, total=False):
    question: str
    category: str
    context: str
    response: str


def classify_node(state: SupportState):
    result = classifier.invoke(state["question"])
    return {"category": result.category}


def lookup_order_node(state: SupportState):
    # This lab uses a simulated order record. Replace with your real database lookup.
    return {
        "context": (
            "Order A1001: shipped, 12 days since order date. "
            "Use the order ID supplied by the customer when connecting a real database."
        )
    }


def retrieve_policy_node(state: SupportState):
    return {"context": format_docs(retriever.invoke(state["question"]))}


def escalate_node(state: SupportState):
    return {
        "response": "This looks like a billing issue. A specialist must review it."
    }


def ask_clarification_node(state: SupportState):
    return {"response": "Could you share a few more details so I can help?"}


answer_prompt = ChatPromptTemplate.from_template(
    "You are a support assistant. Use only this context. If the context does not "
    "contain the answer, say you do not know.\n\n"
    "Context:\n{context}\n\nCustomer: {question}"
)
answer_chain = answer_prompt | llm | parser


def generate_node(state: SupportState):
    answer = answer_chain.invoke({
        "context": state.get("context", ""),
        "question": state["question"],
    })
    return {"response": answer}


def route(state: SupportState) -> str:
    return state["category"]


graph_builder = StateGraph(SupportState)
graph_builder.add_node("classify", classify_node)
graph_builder.add_node("lookup_order", lookup_order_node)
graph_builder.add_node("retrieve_policy", retrieve_policy_node)
graph_builder.add_node("escalate", escalate_node)
graph_builder.add_node("ask_clarification", ask_clarification_node)
graph_builder.add_node("generate", generate_node)
graph_builder.add_edge(START, "classify")
graph_builder.add_conditional_edges("classify", route, {
    "delivery": "lookup_order",
    "refund": "retrieve_policy",
    "billing": "escalate",
    "other": "ask_clarification",
})
graph_builder.add_edge("lookup_order", "generate")
graph_builder.add_edge("retrieve_policy", "generate")
graph_builder.add_edge("generate", END)
graph_builder.add_edge("escalate", END)
graph_builder.add_edge("ask_clarification", END)
support_graph = graph_builder.compile()

# Human-in-the-loop workflow for billing reviews
def human_review_node(state: SupportState):
    decision = interrupt({
        "question": state["question"],
        "ask": "Approve escalation to billing? (yes/no)",
    })
    if decision == "yes":
        return {"response": "Escalated to a billing specialist."}
    return {"response": "Request closed by reviewer."}


hitl_builder = StateGraph(SupportState)
for node_name, node_fn in [
    ("classify", classify_node),
    ("lookup_order", lookup_order_node),
    ("retrieve_policy", retrieve_policy_node),
    ("human_review", human_review_node),
    ("ask_clarification", ask_clarification_node),
    ("generate", generate_node),
]:
    hitl_builder.add_node(node_name, node_fn)

hitl_builder.add_edge(START, "classify")
hitl_builder.add_conditional_edges("classify", route, {
    "delivery": "lookup_order",
    "refund": "retrieve_policy",
    "billing": "human_review",
    "other": "ask_clarification",
})
hitl_builder.add_edge("lookup_order", "generate")
hitl_builder.add_edge("retrieve_policy", "generate")
hitl_builder.add_edge("generate", END)
hitl_builder.add_edge("human_review", END)
hitl_builder.add_edge("ask_clarification", END)

# In-memory checkpointer is suitable for this lab/demo only.
hitl_graph = hitl_builder.compile(checkpointer=InMemorySaver())


# ---------- API request/response schemas ----------
class ChatRequest(BaseModel):
    question: str
    role: str = "customer support assistant"
    tone: str = "professional and empathetic"


class QuestionRequest(BaseModel):
    question: str


class AgentRequest(BaseModel):
    question: str


class ReviewStartRequest(BaseModel):
    question: str
    thread_id: str


class ReviewDecisionRequest(BaseModel):
    thread_id: str
    decision: Literal["yes", "no"]


# ---------- API endpoints ----------
@app.get("/", include_in_schema=False)
@app.get("/ui", include_in_schema=False)
def ui():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest):
    try:
        answer = support_chain.invoke({
            "role": request.role,
            "tone": request.tone,
            "question": request.question,
        })
        return {"answer": answer}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/classify")
def classify_ticket(request: QuestionRequest):
    try:
        ticket = classifier.invoke(request.question)
        return ticket.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/rag")
def answer_from_policy(request: QuestionRequest):
    try:
        answer = rag_chain.invoke(request.question)
        return {"answer": answer}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/agent")
def run_agent(request: AgentRequest):
    try:
        result = support_agent.invoke({
            "messages": [{"role": "user", "content": request.question}]
        })
        last_message = result["messages"][-1]
        return {"answer": last_message.content}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/workflow")
def run_workflow(request: QuestionRequest):
    try:
        result = support_graph.invoke({"question": request.question})
        return {
            "category": result.get("category"),
            "response": result.get("response"),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/review/start")
def start_human_review(request: ReviewStartRequest):
    """Start a workflow; billing cases pause and wait for /review/decision."""
    try:
        config = {"configurable": {"thread_id": request.thread_id}}
        result = hitl_graph.invoke({"question": request.question}, config)
        if "__interrupt__" in result:
            return {
                "status": "waiting_for_review",
                "thread_id": request.thread_id,
                "interrupt": [item.value for item in result["__interrupt__"]],
            }
        return {
            "status": "completed",
            "thread_id": request.thread_id,
            "category": result.get("category"),
            "response": result.get("response"),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/review/decision")
def submit_review_decision(request: ReviewDecisionRequest):
    """Resume a paused billing workflow with a human yes/no decision."""
    try:
        config = {"configurable": {"thread_id": request.thread_id}}
        result = hitl_graph.invoke(Command(resume=request.decision), config)
        return {
            "status": "completed",
            "thread_id": request.thread_id,
            "response": result.get("response"),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# Optional LangSmith tracing is enabled when these values exist in .env.
if os.getenv("LANGSMITH_API_KEY"):
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_PROJECT", "support-assistant-lab")
