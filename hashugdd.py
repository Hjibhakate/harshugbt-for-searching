# hashugdd.py

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import gradio as gr

# Load model and tokenizer
model_name = "gpt2"

print("Loading model for Hashugdd chatbot...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,
    device_map={"": "cpu"}  # Ensure model runs on CPU
)

# Chat history
chat_history = []

# Chatbot response function
def generate_response(user_input):
    global chat_history

    # Update history with user input
    chat_history.append(f"User: {user_input}")
    full_prompt = "\n".join(chat_history) + "\nHashugdd:"

    # Tokenize and generate
    inputs = tokenizer(full_prompt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )

    # Decode output and trim to assistant's reply
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    reply_start = generated_text.find("Hashugdd:")
    reply = generated_text[reply_start + len("Hashugdd:"):].strip().split("\n")[0]

    chat_history.append(f"Hashugdd: {reply}")
    return reply

# Clear chat history
def reset_chat():
    global chat_history
    chat_history = []
    return "Chat history cleared. Start a new conversation!"

# Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("# 🤖 Hashugdd")
    gr.Markdown("Ask me anything!")
    
    with gr.Row():
        input_box = gr.Textbox(lines=2, placeholder="Ask Hashugdd anything...", label="Your Message")
        output_box = gr.Textbox(label="Hashugdd's Response")

    send_button = gr.Button("Send")
    reset_button = gr.Button("Reset Chat")

    send_button.click(fn=generate_response, inputs=input_box, outputs=output_box)
    reset_button.click(fn=reset_chat, inputs=[], outputs=output_box)

demo.queue().launch()
