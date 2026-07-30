
import torch
from transformers import pipeline


def test_gemma():
    print("🚀 Loading Gemma 2 2B model...")
    print("Model size: ~1.5GB (with 4-bit: ~800MB)")

    try:
        # بارگذاری مدل Gemma 2 2B
        pipe = pipeline(
            "text-generation",
            model="google/gemma-2-2b-it",
            device=-1,  # CPU
            torch_dtype=torch.float32,
        )

        prompt = """<start_of_turn>user
سلام! یک جمله کوتاه به زبان فارسی بنویس.<end_of_turn>
<start_of_turn>model
"""

        response = pipe(
            prompt,
            max_new_tokens=50,
            temperature=0.3,
            do_sample=True,
            pad_token_id=pipe.tokenizer.eos_token_id,
        )

        text = response[0]["generated_text"]
        answer = text[len(prompt):].strip()

        print("✅ Success!")
        print(f"Response: {answer}")

    except Exception as e:
        print(f"❌ Failed: {e}")
        print("\n🔧 Trying alternative loading method...")

        # روش جایگزین: بارگذاری مستقیم با AutoModel
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM

            tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b-it")
            model = AutoModelForCausalLM.from_pretrained(
                "google/gemma-2-2b-it",
                torch_dtype=torch.float32,
                device_map="auto"
            )

            inputs = tokenizer(prompt, return_tensors="pt")
            outputs = model.generate(
                inputs.input_ids,
                max_new_tokens=50,
                temperature=0.3,
                do_sample=True,
            )

            answer = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            print("✅ Success with alternative method!")
            print(f"Response: {answer}")

        except Exception as e2:
            print(f"❌ Alternative method also failed: {e2}")
            print("\n💡 Please make sure you have enough RAM (~2GB) and disk space (~1.5GB).")


if __name__ == "__main__":
    test_gemma()