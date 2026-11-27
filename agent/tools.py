def jupyter_code_interpreter_schema(language: str = "r") -> dict:
    """OpenAI-compatible tool schema for executing R or Python code in Jupyter."""
    lang = language.lower()

    if lang == "r":
        lang_name = "R"
        syntax_warning = "The R code to execute. "
    else:
        lang_name = "Python"
        syntax_warning = (
            "The Python code to execute. "
            "IMPORTANT: In certain contexts inside the code (e.g., when printing text), "
            "newline characters MUST be written as escaped '\\n' instead of literal newlines '\n'. "
            "Example: print('Line1\\nLine2') is correct."
        )

    return {
        "type": "function",
        "function": {
            "name": "jupyter_code_interpreter",
            "description": (
                f"Execute {lang_name} code on a Jupyter kernel. "
                "The tool returns standard output (stdout) and any generated plots/images."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": syntax_warning,
                    }
                },
                "required": ["code"],
            },
        },
    }
