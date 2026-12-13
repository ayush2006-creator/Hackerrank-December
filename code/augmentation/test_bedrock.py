#!/usr/bin/env python3
"""Verify local Bedrock API-key authentication and GPT-OSS Converse access."""

import os

from llm_augment_samples import load_local_env


def main() -> None:
    load_local_env()
    if not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
        raise SystemExit("Set AWS_BEARER_TOKEN_BEDROCK in the root .env file first.")
    try:
        import boto3
    except ImportError as exc:
        raise SystemExit("Install or upgrade the SDK: python3 -m pip install --upgrade boto3") from exc

    client = boto3.client(
        "bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1")
    )
    response = client.converse(
        modelId="openai.gpt-oss-120b-1:0",
        messages=[
            {
                "role": "user",
                "content": [{"text": "In one sentence, what is Amazon Bedrock?"}],
            }
        ],
        inferenceConfig={"maxTokens": 512},
    )
    text = "".join(
        block["text"]
        for block in response["output"]["message"]["content"]
        if "text" in block
    )
    if not text:
        raise RuntimeError("Bedrock returned no text content")
    print(text)
    usage = response["usage"]
    print(f"\n[{usage['inputTokens']} in, {usage['outputTokens']} out]")


if __name__ == "__main__":
    main()
