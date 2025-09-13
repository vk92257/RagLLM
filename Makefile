# Makefile for the RAG LLM project

# Target to install Ollama on macOS using Homebrew
install_ollama:
	@echo "Installing Ollama for macOS..."
	@if ! command -v brew &> /dev/null; then \
		echo "Homebrew not found. Please install Homebrew first."; \
		exit 1; \
	fi
	@brew install ollama

# Target to install the Ollama models
install_models:
	@echo "Pulling the Ollama language model..."
	@ollama start
	@ollama pull deepseek-r1:1.5b
	@echo "Pulling the Ollama embedding model..."
	@ollama pull embeddinggemma

# Target to install Python dependencies
install_deps:
	@echo "Installing Python dependencies..."
	@pip install -r requirements.txt

# Target to run the main script
run:
	@echo "Running the main script..."
	@python3 main.py

# Target to set up everything and run the project
all: install_ollama install_models install_deps run

.PHONY: install_ollama install_models install_deps run all
