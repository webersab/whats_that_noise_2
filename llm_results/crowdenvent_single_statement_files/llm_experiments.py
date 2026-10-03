import re
import requests
import json
import pandas as pd

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {"type": "boolean"},
            "minItems": 12,
            "maxItems": 12,
        }
    },
    "required": ["answers"],
}

ANSWER_SCHEMA_2 = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {"type": "boolean"},
            "minItems": 1,
            "maxItems": 1,
        }
    },
    "required": ["answers"],
}

def generate_with_ollama(prompt: str, model: str = "qwen3.5:35b", retries: int = 2) -> str:
    url = "http://localhost:11434/api/generate"

    payload = {
        "model": model,
        "prompt": prompt,
        "format": ANSWER_SCHEMA_2,
        "stream": False,
        # Qwen reasoning models may put output into `thinking` unless disabled.
        "think": False,
        # reduce mode-collapse from fully deterministic decoding
        "options": {
            "temperature": 0.2,
            "top_p": 0.9,
            "repeat_penalty": 1.05
        },
    }

    last_response = ""
    for _ in range(retries + 1):
        response = requests.post(url, json=payload, timeout=300)
        response.raise_for_status()
        data = response.json()
        response_text = data.get("response", "")
        thinking_text = data.get("thinking", "")

        # Fallback for models that return content only in `thinking`.
        last_response = (response_text or thinking_text or "").strip()

        try:
            parse_llm_response(last_response)
            return last_response
        except Exception:
            continue

    return last_response

def parse_llm_response_for_disagreement(response: str) -> dict:
    lines = response.split("\n")
    result = {}
    for line in lines:
        if line.startswith("Likelihood of disagreement:"):
            result["likelihood_of_disagreement"] = line.replace("Likelihood of disagreement:", "").strip()
        elif line.startswith("Reason for disagreement:"):
            result["reason_for_disagreement"] = line.replace("Reason for disagreement:", "").strip()
    return result

def parse_llm_response_for_standalone_reference(response: str) -> str:
    if "reference" in response.lower():
        return "reference"
    elif "standalone" in response.lower():
        return "standalone"
    else:
        return "unknown"

def parse_llm_response_for_true_false(response: str) -> bool:
    response = response.strip().lower()
    if response == "true":
        return True
    elif response == "false":
        return False
    else:
        raise ValueError(f"Invalid boolean response from LLM: {response}")

def parse_llm_response(response: str) -> pd.DataFrame:
    response = response.strip()

    if not response:
        raise ValueError("LLM returned an empty response.")

    # Handle optional markdown code fences
    if response.startswith("```"):
        response = re.sub(r"^```[a-zA-Z]*\n?", "", response)
        response = re.sub(r"\n?```$", "", response).strip()

    # If model adds extra text, extract first JSON object
    if not response.startswith("{"):
        match = re.search(r"\{.*\}", response, flags=re.DOTALL)
        if match:
            response = match.group(0)

    try:
        data = json.loads(response)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON from LLM: {response[:500]}") from e

    if "answers" not in data:
        raise ValueError("Response does not contain an 'answers' field.")

    answers = data["answers"]
    if not isinstance(answers, list):
        raise ValueError("Field 'answers' must be a list.")
    if len(answers) != 12:
        raise ValueError(f"Expected 12 answers, got {len(answers)}.")
    if not all(isinstance(x, bool) for x in answers):
        raise ValueError("All answers must be booleans.")

    df = pd.DataFrame({
        "question_id": range(1, len(answers) + 1),
        "answer": answers
    })

    return df

if __name__ == "__main__": 

    prompt_ex_1 = "Given a text and a label set, give me the likelihood that annotators will disagree and the reason for disagreement. \n"\
        f"Text: hidden_emo_text Label set: candidate_emotions.\n"\
        "The available options are anger, boredom, disgust, fear, guilt, joy, pride, relief, sadness, shame, surprise and trust.\n"\
        "Please answer in the follwing format: \n"\
        "Likelihood of disagreement: [0-100]% \n"\
        "Reason for disagreement: [reason] \n"\
        "Keep your answer short."
    
    prompt_ex_2 = "Given a text and a label set, give me the likelihood that annotators will disagree and the reason for disagreement out of 11 possible options for disagreement. Several options can apply simultaneously. \n"\
        f"Text: hidden_emo_text Label set: candidate_emotions. \n"\
        "The available options are anger, boredom, disgust, fear, guilt, joy, pride, relief, sadness, shame, surprise and trust.\n"\
        "Options for disagreement: "\
        "The described event could evoke either of the emotions.\n"\
        "Both emotions occur at the same time.\n" \
        "Both assigned emotions are very similar to each other.\n"\
        "The emotional tone shifts within the text, and I focused on a different segment than the other annotator.\n" \
        "The overall topic of the text aligns with one emotion, but the concrete event aligns with the other emotion (e.g., the overall topic is illness but the text expresses joy).\n"\
        "The correct label is missing from the available options, so I had to choose the \"least wrong\" option. The available options are anger, boredom, disgust, fear, guilt, joy, pride, relief, sadness, shame, surprise and trust.\n"\
        "The text misses information that would clarify which emotion is correct.\n"\
        "The text references a topic or entity that is not explained in the text and different context knowledge might lead to different interpretations.\n"\
        "The label the other annotator picked is wrong.\n"\
        "The disagreement between labels comes from different life experiences.\n" \
        "The disagreement between labels reflects differences in personality.\n"\
        "The disagreement between labels reflects different moral values.\n"\
        "Please answer in the follwing format: \n"\
        "Likelihood of disagreement: [0-100]% \n"\
        "Reason for disagreement: [reason] \n"\
    
    prompt_ex_3 = "Given a text and a label set, give me the likelihood that annotators will disagree and the reason for disagreement out of 11 possible options for disagreement. Several options can apply simultaneously. \n"\
        f"Text: hidden_emo_text Label set: candidate_emotions. \n"\
        "The available options are anger, boredom, disgust, fear, guilt, joy, pride, relief, sadness, shame, surprise and trust.\n"\
        "Options for disagreement: "\
        "Textual reasons: the text is ambigous and could be interpreted in different ways.\n"\
        "Label reasons: the correct label is missing or the lables are too similar to each other.\n"\
        "Annotator reasons: the disagreement between labels comes from different life experiences, personality or moral values.\n"\
        "Please answer in the follwing format: \n"\
        "Likelihood of disagreement: [0-100]% \n"\
        "Reason for disagreement: [reason] \n"\
        
    prompt = " Given the follwoing text post, please tell me whether the post refers to a previos post or if it is a standalone post.\n"\
        "Evidence for a reference to a previous post would be the use of pronouns that refer to something mentioned in a previous post (e.g., she, it, they, them, you). \n"\
        "An example text for a reference: 'I didn't see any thinning spot. Again, it could very well just be the way his hair is cut this season.' \n"\
        "An example text for a standalone post: 'Calm down and relax are the worst things to say to a woman, ever.' \n"\
        "Do not give any explanation, just answer either 'reference' or 'standalone'.\n"\
        "This is the text: hidden_emo_text \n"\
        
    prompt_two = "You are classifying a short text post.\n"\
        "Your task is to decide whether the post depends on a previous post in the conversation to be fully understood.\n"\
        "Classify the post as:\n"\
        "- reference: The post only makes full sense if another prior post is known. It explicitly continues, reacts to, or relies on specific content from a previous post.\n"\
        "- standalone: The post can be fully understood without any prior context.\n"\
        "Important:\n"\
        "- The presence of pronouns (he, she, it, they, you, etc.) does NOT by itself indicate a reference.\n"\
        "- A post is only a reference if it clearly depends on external/contextual information such as:\n"\
        " • answering or reacting to something previously said (e.g., “that’s not true”, “I agree with this”, “this is wrong”)\n"\
        " • referring to an earlier claim, object, or situation without restating it\n"\
        " • using deictic references tied to unseen context (e.g., “this is incorrect”, “that one was better”)\n"\
        "- If the post is understandable on its own without needing missing prior content, label it standalone.\n"\
        "Return ONLY one word: reference or standalone.\n"\
        "\n"\
        "Text:\n"\
        "hidden_emo_text\n"

    prompt_4 = "You are a text classification assistant.\n"\
        "\n"\
        "Task: For each statement, decide whether it is a PLAUSIBLE explanation for why two annotators might disagree about the emotion labels for this text.\n"\
        "\n"\
        "Decision rule:\n"\
        "- true = plausible given the text and candidate emotions\n"\
        "- false = not plausible or contradicted\n"\
        "- Use only the text and candidate emotions.\n"\
        "- Do not require explicit proof in the text.\n"\
        "- Evaluate each statement independently.\n"\
        "- answers[i] must correspond to statement i.\n"\
        "- Return exactly 12 booleans.\n"\
        "- Return ONLY valid JSON with key \"answers\".\n"\
        "- No explanation, no markdown.\n"\
        "\n"\
        "Text:\n"\
        "\"\"\"\n"\
        "{{TEXT}}\n"\
        "\"\"\"\n"\
        "Candidate emotions:\n"\
        "\"\"\"\n"\
        "{{EMOTIONS}}\n"\
        "\"\"\"\n"\
        "Statements:\n"\
        "1. The described event could evoke either of the emotions.\n"\
        "2. Both emotions occur at the same time.\n"\
        "3. Both assigned emotions are very similar to each other.\n"\
        "4. The emotional tone shifts within the text, and I focused on a different segment than the other annotator.\n"\
        "5. The overall topic of the text aligns with one emotion, but the concrete event aligns with the other emotion.\n"\
        "6. The correct label is missing from the available options, so I had to choose the least wrong option.\n"\
        "7. The text misses information that would clarify which emotion is correct.\n"\
        "8. The text references a topic or entity not explained in the text, so context knowledge may change interpretation.\n"\
        "9. The label the other annotator picked is wrong.\n"\
        "10. The disagreement comes from different life experiences.\n"\
        "11. The disagreement reflects differences in personality.\n"\
        "12. The disagreement reflects different moral values.\n"\
        "]\n"\
        "\n"\
        "Output:\n"

    prompt_5 = "You are a text classification assistant.\n"\
        "\n"\
        "Task: Decide whether the following statement is a PLAUSIBLE explanation for why two annotators might disagree about the emotion labels for this text.\n"\
        "\n"\
        "Decision rule:\n"\
        "- true = plausible given the text and candidate emotions\n"\
        "- false = not plausible or contradicted\n"\
        "- Use only the text and candidate emotions.\n"\
        "- Do not require explicit proof in the text.\n"\
        "- Return ONLY valid JSON with key \"answer\".\n"\
        "- \"answer\" must be a boolean: true or false.\n"\
        "- No explanation, no markdown.\n"\
        "\n"\
        "Text:\n"\
        "\"\"\"\n"\
        "{{TEXT}}\n"\
        "\"\"\"\n"\
        "Candidate emotions:\n"\
        "\"\"\"\n"\
        "{{EMOTIONS}}\n"\
        "\"\"\"\n"\
        "Statement:\n"\
        "\"\"\"\n"\
        "{{STATEMENT}}\n"\
        "\n"\
        "Output:\n"\
        "{\"answer\": true}\n"\
        "or\n"\
        "{\"answer\": false}\n"

    statements = [
    "The described event could evoke either of the emotions.",
    "Both emotions occur at the same time.",
    "Both assigned emotions are very similar to each other.",
    "The emotional tone shifts within the text, and I focused on a different segment than the other annotator.",
    "The overall topic of the text aligns with one emotion, but the concrete event aligns with the other emotion.",
    "The correct label is missing from the available options, so I had to choose the least wrong option.",
    "The text misses information that would clarify which emotion is correct.",
    "The text references a topic or entity not explained in the text, so context knowledge may change interpretation.",
    "The label the other annotator picked is wrong.",
    "The disagreement comes from different life experiences.",
    "The disagreement reflects differences in personality.",
    "The disagreement reflects different moral values.",
]
    # "deepseek-r1:8b", "deepseek-r1:70b", "llama3:8b", "llama3.3:70b", "qwen3.5:35b", "qwen3.5:9b" 
    models = ["deepseek-r1:8b", "deepseek-r1:70b"]
   
    df = pd.read_csv("/home/ba6jg5/code/whats_that_noise/low_agreement_texts_manually_labeled_updated.csv")

    result_df = pd.DataFrame()

    for model in models:
        statment_count = 1
        for statement in statements:
            i = 0
            for index, row in df.iterrows():
                hidden_emo_text = row["hidden_emo_text"]
                candidate_emotions = row["candidate_emotions"]

                # FIX: replace the actual placeholders used in prompt_4
                prompt = prompt_5.replace("{{TEXT}}", hidden_emo_text).replace("{{EMOTIONS}}", candidate_emotions).replace("{{STATEMENT}}", statement)
                #print(f"Prompt for row {index}: {prompt}")

                response = generate_with_ollama(prompt, model=model)
                #print(f"Response for row {index}: {response}")
                i += 1
                print(f"Processed {i} rows, statement {statment_count}")

                try:
                    #response_df = parse_llm_response(response)
                    if "true" in response.lower():
                        response_bool = True
                    elif "false" in response.lower():
                        response_bool = False
                    else:
                        raise ValueError(f"Invalid boolean response from LLM: {response}")
                    response_df = pd.DataFrame({
                        "question_id": [statment_count],
                        "answer": [response_bool]
                    })
                except ValueError as e:
                    print(f"Skipping row {index} due to parse error: {e}")
                    continue

                response_df["text_id"] = row["text_id"]
                response_df = response_df.pivot(index="text_id", columns="question_id", values="answer").reset_index()
                #response_df.columns = ["text_id"] + [f"question_{i}" for i in range(1, 13)]
                result_df = pd.concat([result_df, response_df], ignore_index=True)

                if (index + 1) % 10 == 0:
                    result_df.to_csv(f"/home/ba6jg5/code/whats_that_noise/crowdenvent_itemized_{model}_statement_{statment_count}.csv", index=False)

            # save the df to a new csv file
            result_df.to_csv(f"/home/ba6jg5/code/whats_that_noise/crowdenvent_itemized_{model}_statement_{statment_count}.csv", index=False)
            #delete the df so the next statement will not append to the previous statement's results
            del result_df
            result_df = pd.DataFrame()
            statment_count += 1

    # i = 0
    # for index, row in df.iterrows():
    #     hidden_emo_text = row["hidden_emo_text"]
    #     candidate_emotions = row["candidate_emotions"]

    #     # FIX: replace the actual placeholders used in prompt_4
    #     prompt = prompt_4.replace("{{TEXT}}", hidden_emo_text).replace("{{EMOTIONS}}", candidate_emotions)

    #     response = generate_with_ollama(prompt)
    #     #print(f"Response for row {index}: {response}")
    #     i += 1
    #     print(f"Processed {i} rows")

    #     try:
    #         response_df = parse_llm_response(response)
    #     except ValueError as e:
    #         print(f"Skipping row {index} due to parse error: {e}")
    #         continue

    #     response_df["text_id"] = row["text_id"]
    #     response_df = response_df.pivot(index="text_id", columns="question_id", values="answer").reset_index()
    #     response_df.columns = ["text_id"] + [f"question_{i}" for i in range(1, 13)]
    #     result_df = pd.concat([result_df, response_df], ignore_index=True)

    #     if (index + 1) % 10 == 0:
    #         result_df.to_csv("/home/ba6jg5/code/whats_that_noise/crowdenvent_200_qwen3.5:35b.csv", index=False)

    # # save the df to a new csv file
    # result_df.to_csv("/home/ba6jg5/code/whats_that_noise/crowdenvent_200_qwen3.5:35b.csv", index=False)

