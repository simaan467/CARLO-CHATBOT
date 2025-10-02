from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory
import os
from dotenv import load_dotenv
from langchain.chains import ConversationChain
from fastapi.middleware.cors import CORSMiddleware
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or your frontend URL, e.g., "http://localhost:5500"
    allow_credentials=True,
    allow_methods=["*"],  
    allow_headers=["*"],
)
load_dotenv()  # load GOOGLE_API_KEY
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")



# Set up Jinja2Templates to use the 'templates' directory
templates = Jinja2Templates(directory="templates")

# Setup Gemini LLM with LangChain
llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro")
memory = ConversationBufferMemory(return_messages=True)
conversation = ConversationChain(llm=llm, memory=memory, verbose=True)

# Request body schema
class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
async def chat(request: ChatRequest):
    response = conversation.predict(input=request.message)
    return {"reply": response}

# Serve HTML page
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})