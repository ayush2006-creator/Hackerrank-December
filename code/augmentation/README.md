# Label-preserving sample augmentation

Run from the repository root:

```bash
python3 code/augmentation/augment_samples.py
```

The command writes `code/augmentation/generated/sample_plan_augmentation.jsonl`.
It creates three records for each of the 37 worked samples:

- the unmodified question;
- a decision-context variant; and
- an evidence-first variant.

Every record retains the original request object, `source_case_id`, and exact
worked-plan label. The augmentation changes only `augmented_question`; it does
not fabricate delivery performance, modify numeric constraints, or create
labels for scored requests. The official `dataset/` files remain unchanged.

## Model-assisted semantic augmentation

`llm_augment_samples.py` creates semantic paraphrases with the same source
labels. It sends only worked sample requests and never reads or writes scored
requests. Each response must be valid JSON and pass literal-token checks for
dates, amounts, percentages, IDs, and other numeric constraints before it is
written.

### Amazon Bedrock

Configure AWS credentials locally through your usual AWS profile, SSO, role,
or environment variables. A Bedrock API key generated in the Bedrock console
belongs in `AWS_BEARER_TOKEN_BEDROCK` in the root `.env` file. Your chosen
model must be enabled in the selected region and your identity must have
`bedrock:InvokeModel` permission.

```bash
python3 -m pip install boto3
python3 code/augmentation/llm_augment_samples.py \
  --provider bedrock \
  --region us-east-1 \
  --model amazon.nova-lite-v1:0
```

Run a one-case smoke test first by adding `--max-cases 1` and a temporary
`--output` path. Bedrock charges for model invocations.

For the OpenAI GPT-OSS 120B model shown in the Bedrock console, use:

```bash
python3 code/augmentation/llm_augment_samples.py \
  --provider bedrock \
  --region us-east-1 \
  --model openai.gpt-oss-120b-1:0 \
  --max-cases 1 \
  --output /tmp/augmentation-smoke.jsonl
```

Run `python3 code/augmentation/test_bedrock.py` first to verify the key and
model with a single short request.

### Local Ollama

Install Ollama, pull an instruct model, and run the local service. For example:

```bash
ollama pull qwen2.5:7b-instruct
python3 code/augmentation/llm_augment_samples.py \
  --provider ollama \
  --model qwen2.5:7b-instruct
```

The local runner calls `http://localhost:11434/api/chat`; override it with
`--ollama-url` if needed. No cloud API key is required for this path.
