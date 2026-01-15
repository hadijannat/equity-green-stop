# Contributing to Equity Green-Stop

Thank you for your interest in contributing to Equity Green-Stop! This document provides guidelines and instructions for contributing.

## 🚀 Getting Started

### Development Setup

1. **Fork and clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/equity-green-stop.git
   cd equity-green-stop
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install development dependencies**
   ```bash
   pip install -e ".[dev]"
   ```

4. **Install pre-commit hooks**
   ```bash
   pre-commit install
   ```

## 📝 Code Style

We use the following tools to maintain code quality:

- **Ruff** for linting and formatting
- **mypy** for type checking
- **pytest** for testing

Run checks locally before committing:
```bash
ruff check src/
ruff format src/
mypy src/
pytest tests/ -v
```

## 🔀 Submitting Changes

1. Create a feature branch from `main`
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes with clear, descriptive commits

3. Ensure all tests pass and code style checks are clean

4. Push to your fork and submit a Pull Request

## 🐛 Reporting Issues

When reporting issues, please include:
- A clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Python version and OS
- Relevant configuration files (sanitized)

## 💡 Feature Requests

We welcome suggestions! Please open an issue with:
- Clear description of the feature
- Use case and motivation
- Possible implementation approach (optional)

## 📜 License

By contributing, you agree that your contributions will be licensed under the MIT License.
