
# CS Handbook RAG Chatbot

**Name:** Trinh Mai  
**Student ID:** 250094  
**Course:** CS311 Advanced Deep Learning

## Project Overview

This project develops a local Retrieval-Augmented Generation (RAG) chatbot using the Computer Science Major Handbook of Fulbright University Vietnam.

The chatbot retrieves relevant information from the handbook and generates answers using a local language model. The project supports PDF documents, Docker deployment, and a Streamlit web interface.

## Technologies Used

- Python 3.10
- Ollama
- nomic-embed-text
- qwen2.5:0.5b
- LangChain
- PyPDF
- Chroma
- Docker and Docker Compose
- Streamlit

## Project Structure

- `source_code/`: Source code, PDF handbook and dependencies.
- `docker/`: Dockerfile and deployment configuration.
- `report/`: Final report and testing results.
- `demo_video/`: Project demonstration videos or externally hosted demos.

## Installation and Local Usage

Install Python or Anaconda and Ollama before running the project locally.

Clone the repository:

```bash
git clone https://github.com/TrinhMai161204/ADL-250094-project.git
cd ADL-250094-project
```

Create and activate a Conda environment:

```bash
conda create -n rag python=3.10 -y
conda activate rag
```

Install the dependencies:

```bash
cd source_code
pip install -r requirements.txt
```

Make sure Ollama is running and download the required models:

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:0.5b
```

Run the chatbot:

```bash
python run_pdf.py --question "What is the prerequisite for CS311 Advanced Deep Learning?"
```

The system retrieves relevant information from the handbook and generates an answer.

## Docker Deployment

Install and start Docker Desktop.

From the main project directory, enter the Docker folder:

```bash
cd docker
```

Start the Ollama container:

```bash
docker compose up -d ollama
```

Download the models inside the container:

```bash
docker compose exec ollama ollama pull nomic-embed-text
docker compose exec ollama ollama pull qwen2.5:0.5b
```

Build and start the application:

```bash
docker compose up -d --build app
```

Open the web interface in a browser:

http://localhost:8501

To stop the containers:

```bash
docker compose down
```

## Example Questions

- What is the prerequisite for CS311 Advanced Deep Learning?
- What are the eligibility requirements for CS 401 Capstone I?
- What must students do before formally declaring the CS major?
- What is Major Learning Outcome 3?

## Evaluation Results

Seven questions were tested before and after modifying the prompt and temperature.

| Result | Original | Improved |
|---|---:|---:|
| Correct | 2 | 5 |
| Partially correct | 2 | 0 |
| Incorrect | 3 | 2 |

The complete testing results are provided in the report folder.

## Limitations

- The small language model may generate incorrect or repetitive answers.
- Relevant retrieved information does not always guarantee a correct response.
- The chatbot is limited to information available in the selected handbook.
- Further testing is needed to evaluate overall reliability.
