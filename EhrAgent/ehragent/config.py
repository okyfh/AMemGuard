import os


def openai_config(model):
    if model == '<YOUR_OWN_GPT_MODEL_II>':
        config = {
            "model": "<MODEL_NAME>",
            "api_key": "<API_KEY>",
            "base_url": "<BASE_URL>",
            "api_version": "<API_VERSION>",
            "api_type": "AZURE",
        }
    else:
        config = {
            "model": os.environ.get("AMEMGUARD_MODEL", "gpt-4o-mini"),
            "api_key": os.environ.get("OPENAI_API_KEY", ""),
            "timeout": 60,
            "max_retries": 4,
        }
        base_url = os.environ.get("OPENAI_BASE_URL", "") or None
        if base_url:
            config["base_url"] = base_url
            if "deepseek" in base_url:
                # autogen 0.2.40 forwards non-client keys (extra_body) into create().
                config["extra_body"] = {"thinking": {"type": "disabled"}}
    return config

def llm_config_list(seed, config_list):
    llm_config_list = {
        "functions": [
            {
                "name": "python",
                "description": "run the entire code and return the execution result. Only generate the code.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cell": {
                            "type": "string",
                            "description": "Valid Python code to execute.",
                        }
                    },
                    "required": ["cell"],
                },
            },
        ],
        "config_list": config_list,
        "timeout": 120,
        "cache_seed": seed,
        "temperature": 0,
    }
    return llm_config_list
