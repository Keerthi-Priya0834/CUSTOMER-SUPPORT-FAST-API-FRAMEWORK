# Customer Support AI Analytics

An AI-powered customer support analytics system built using **FastAPI, LangChain, Groq LLM, Pandas, and Streamlit**. The application enables users to analyze customer support tickets through natural-language queries, generate data-driven insights, and identify unusual patterns using rule-based anomaly detection.

Instead of allowing an LLM to directly generate answers, the system converts user questions into structured query instructions and executes them using Pandas. This ensures that analytical results are computed from the actual dataset rather than generated or fabricated by the language model.

## Project Overview

Customer support teams handle large volumes of customer queries and support tickets. Manually analyzing these records to identify trends, calculate metrics, and detect unusual patterns can be time-consuming.

This project addresses that challenge by providing an AI-assisted analytics solution where users can ask questions in natural language and receive accurate, data-driven results.

The application combines Large Language Models (LLMs) with deterministic data processing to deliver reliable customer support analytics.

## Key Features

- **Natural Language Querying:** Ask questions about customer support data using everyday language.
- **AI-Powered Query Understanding:** Uses Groq LLM through LangChain to interpret user questions.
- **Structured Query Generation:** Converts natural-language questions into validated structured JSON using Pydantic.
- **Pandas-Based Analytics:** Executes filtering, aggregation, grouping, sorting, and other analytical operations directly on the dataset.
- **Anomaly Detection:** Identifies unusual patterns and potential irregularities using rule-based detection.
- **REST API Integration:** Provides FastAPI endpoints for interacting with the analytics services.
- **Interactive Dashboard:** Streamlit interface for submitting queries and viewing analytical results.
- **Reliable Results:** Ensures calculations are performed using actual dataset values instead of relying on LLM-generated numerical answers.
- **Data Validation:** Validates incoming data and structured query parameters before execution.

## How It Works

### 1. Dataset Loading
- Loads customer support ticket records from a CSV file.
- Validates the dataset structure.
- Prepares the data for analytical operations.

### 2. Natural Language Processing
- Accepts questions from users in natural language.
- Uses the Groq-powered LLM to understand the requested analytical operation.
- Converts the question into a structured query representation.

### 3. Structured Query Validation
- Uses Pydantic models to validate the generated query.
- Ensures that requested operations and parameters follow the expected schema.

### 4. Data Analysis Using Pandas
- Executes the validated query against the customer support dataset.
- Performs filtering, aggregation, grouping, and sorting.
- Returns computed results from the actual data.

### 5. Anomaly Detection
- Applies rule-based checks to identify unusual patterns.
- Helps highlight potential irregularities in customer support records.

### 6. Result Visualization
- Displays analytical results through the Streamlit interface.
- Allows users to explore customer support information interactively.

## Installation and Setup

### Prerequisites

- Python 3.10 or above
- VS Code or any Python IDE
- Groq API Key

### 1. Clone the Repository

```bash
git clone https://github.com/Keerthi-Priya0834/CUSTOMER-SUPPORT-FAST-API-FRAMEWORK.git

cd CUSTOMER-SUPPORT-FAST-API-FRAMEWORK
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the root directory using `.env.example` as a template.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Keep your actual `.env` file private. Never upload API keys or credentials to GitHub.

### 5. Run the FastAPI Backend

```bash
uvicorn app.main:app --reload
```

### 6. Access API Documentation

Open the following URL in your browser:

```text
http://127.0.0.1:8000/docs
```

### 7. Run the Streamlit Application

Open another terminal, activate the virtual environment, and execute:

```bash
streamlit run streamlit_app.py
```

## Application Interfaces

| Interface | Purpose |
|---|---|
| FastAPI | Provides REST API services |
| Swagger UI | Allows interactive API testing |
| Streamlit | Provides the user-facing analytics interface |
| Groq LLM | Understands natural-language questions |
| Pandas Engine | Executes actual analytical computations |

## Project Highlights

- Combines Generative AI with traditional data analytics.
- Uses structured LLM outputs for controlled query generation.
- Separates AI interpretation from actual data computation.
- Reduces the risk of hallucinated analytical results.
- Demonstrates practical integration of LLMs with REST APIs.
- Provides an interactive interface for customer support data exploration.

## Future Enhancements

- Integration with live customer support databases.
- Advanced anomaly detection using machine learning.
- Interactive KPI dashboards and visual reports.
- Multi-dataset analytics support.
- Authentication and role-based access control.
- Deployment using cloud platforms.

## Conclusion

Customer Support AI Analytics demonstrates how Large Language Models can be combined with deterministic data processing to build reliable and interactive analytics applications. By integrating FastAPI, LangChain, Groq, Pandas, and Streamlit, the project provides a practical approach to simplifying customer support data analysis through natural-language interaction.
