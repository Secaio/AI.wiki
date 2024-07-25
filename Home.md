# Welcome to the **AI Agent** Age!

## Fine-Tuning Llama 3 on Kaggle & Hugging Face: A Step-by-Step Guide
We'll fine-tune Llama 3 on a dataset of patient-doctor conversations, creating a model tailored for medical dialogue. Our goal is to create and training an Ai Agent to be used as a Virtual Doctor for a Medical Clinic in South of Brazil. 

## What is Llama 3
Meta has released a new series of large language models (LLMs) called Llama 3, a collection of pre-trained and instruction-tuned text-to-text models. 
Llama 3 is an auto-regressive language model that uses an optimized transformer architecture. Both pre-trained and instruction-tuned models come with 8B and 70B parameters with a context length of 8K tokens. 

Llama 3 8B is the most liked LLM on Hugging Face. Its instruction-tuned version is better than Google’s Gemma 7B-It and Mistral 7B Instruct on various performance metrics. The 70B instruction-tuned version has surpassed Gemini Pro 1.5 and Claude Sonnet on most performance metrics. Meta trained Llama 3 on a new mix of publicly available online data, with a token count of over 15 trillion tokens. The 8B model has a knowledge cutoff of March 2023, while the 70B model has a cutoff of December 2023. The models use Grouped-Query Attention (GQA), which reduces memory bandwidth and improves efficiency.

The Llama 3 models have been released under a custom commercial license. To access the model, you need to fill out the form with your name, affiliation, and email and accept the terms and conditions. If you use different email addresses for different platforms like Kaggle and Hugging Face, you may need to fill out the form multiple times.

## Fine-Tuning Llama 3 how's to
For this tutorial, we’ll fine-tune the Llama 3 8B-Chat model using the [ruslanmv/ai-medical-chatbot](https://huggingface.co/datasets/ruslanmv/ai-medical-chatbot) dataset. The dataset contains 250k dialogues between a patient and a doctor. We’ll use the Kaggle Notebook to access this model and free GPUs.

### Setting up
Before we launch the Kaggle Notebook, fill out the [Meta download form](https://llama.meta.com/llama-downloads/) with your Kaggle email address, then go to the [Llama 3](https://www.kaggle.com/models/metaresearch/llama-3) model page on Kaggle and accept the agreement. The approval process may take one to two days.

Let’s now take the following steps:

1. Launch the new Notebook on Kaggle, and add the Llama 3 model by clicking the + Add Input button, selecting the Models option, and clicking on the plus + button beside the Llama 3 model. After that, select the right framework, variation, and version, and add the model.

2. Go to the Session options and select the GPU P100 as an accelerator.

3. Generate the Hugging Face and Weights & Biases token, and create the Kaggle Secrets. You can create and activate the Kaggle Secrets by going to Add-ons > Secrets > Add a new secret.

4. Initiate the Kaggle session by installing all the necessary Python packages.
![image](https://github.com/user-attachments/assets/440642f5-d528-46d7-8bcc-23fa3197d450)

5. Import the necessary Python pages for loading the dataset, model, and tokenizer and fine-tuning.
![image](https://github.com/user-attachments/assets/6f1fe50f-cc39-45dd-af04-5ae0501cc68e)

6. We’ll be tracking the training process using the Weights & Biases and then saving the fine-tuned model on Hugging Face, and for that, we have to log in to both Hugging Face Hub and Weights & Biases using the API key.
![image](https://github.com/user-attachments/assets/a6fa7015-ef6d-4568-994d-17e5d9e73b9f)

7. Set the base model, dataset, and new model variable. We’ll load the base model from Kaggle and the dataset from the HugginFace Hub and then save the new model.
![image](https://github.com/user-attachments/assets/4cb062c6-1132-4f30-aaed-427af9f17470)

8. Set the data type and attention implementation.
![image](https://github.com/user-attachments/assets/3204f533-0a16-4b5a-b882-bea56c23ae5e)

## Loading the model and tokenizer
In this part, we’ll load the model from Kaggle. However, due to memory constraints, we’re unable to load the full model. Therefore, we’re loading the model using 4-bit precision.

Our goal in this project is to reduce memory usage and speed up the fine-tuning process.
![image](https://github.com/user-attachments/assets/f73e0dc7-013e-46f7-856b-83ecaf736d93)


Load the tokenizer and then set up a model and tokenizer for conversational AI tasks. By default, it uses the chatml template from OpenAI, which will convert the input text into a chat-like format.
![image](https://github.com/user-attachments/assets/48a5886d-9887-45c3-b1f3-28b7d2e269c2)

## Adding the adapter to the layer
Fine-tuning the full model will take a lot of time, so to improve the training time, we’ll attach the adapter layer with a few parameters, making the entire process faster and more memory-efficient.
![image](https://github.com/user-attachments/assets/0b958a6f-7b02-4864-9c69-f8465bd4207b)

## Loading the dataset
To load and pre-process our dataset, we:

1. Load the [ruslanmv/ai-medical-chatbot](https://huggingface.co/datasets/ruslanmv/ai-medical-chatbot?row=0) dataset, shuffle it, and select only the top 1000 rows. This will significantly reduce the training time.

2. Format the chat template to make it conversational. Combine the patient questions and doctor responses into a "text" column.

3. Display a sample from the text column (the “text” column has a chat-like format with special tokens).
![image](https://github.com/user-attachments/assets/652f2ec8-8d42-4308-87c5-a120d65d8978)

4. Split the dataset into a training and validation set.
![image](https://github.com/user-attachments/assets/c49ca453-3b9c-4851-84a9-4d1a08f5eab1)

## Complaining and training the model
We are setting the model hyperparameters so that we can run it on the Kaggle. You can learn about each hyperparameter by reading the [Fine-Tuning Llama 2](https://www.datacamp.com/tutorial/fine-tuning-llama-2) tutorial.

We are fine-tuning the model for one epoch and logging the metrics using the Weights and Biases.
![image](https://github.com/user-attachments/assets/27796349-d76c-41d7-8cdf-53b77be8005c)

We’ll now set up a supervised fine-tuning (SFT) trainer and provide a train and evaluation dataset, LoRA configuration, training argument, tokenizer, and model. We’re keeping the max_seq_length to 512 to avoid exceeding GPU memory during training.
![image](https://github.com/user-attachments/assets/7b0fe0e6-eea4-4840-a4d5-1e270c3f2c28)

We’ll start the fine-tuning process by running the following code.
![image](https://github.com/user-attachments/assets/2da5cffe-1dde-449f-bc46-0d63265f85e4)

Both training and validation losses have decreased. Consider training the model for three epochs on the full dataset for better results.
![image](https://github.com/user-attachments/assets/3bcd8946-909b-4b13-9d59-cb398a7259e6)

## Model evaluation
When you finish the Weights & Biases session, it’ll generate the run history and summary.
![image](https://github.com/user-attachments/assets/a5645a71-a8bd-4ef2-bb1b-8233bc652d0b)

![image](https://github.com/user-attachments/assets/95582a8e-51e7-4396-bc98-814cb9c7b97c)

The model performance metrics are also stored under the specific project name on your Weights & Biases account.
![image](https://github.com/user-attachments/assets/58580fb8-7dce-4f25-9362-dafe326494cd)

Let’s evaluate the model on a sample patient query to check if it’s properly fine-tuned.

To generate a response, we need to convert messages into chat format, pass them through the tokenizer, input the result into the model, and then decode the generated token to display the text.
![image](https://github.com/user-attachments/assets/8d3d703b-f0e4-458b-9f08-c1e32fea6b6e)

![image](https://github.com/user-attachments/assets/de2eb965-19c7-447d-9d8a-b78ae78753f6)

It turns out we can get average results even with one epoch.

## Saving the model file
We’ll now save the fine-tuned adapter and push it to the Hugging Face Hub. The Hub API will automatically create the repository and store the adapter file.
![image](https://github.com/user-attachments/assets/471c8a63-67b4-4be6-9b03-cb70bcb36295)

![image](https://github.com/user-attachments/assets/62f51c0b-9b2e-4039-972f-a631df9828ac)

As we can see, our save adapter file is significantly smaller than the base model.

Ultimately, we’ll save the notebook with the adapter file to merge it with the base model in the new notebook.

To save the Kaggle Notebook, click the Save Version button at the top right, select the version type as Quick Save, open the advanced setting, select Always save output when creating a Quick Save, and then press the Save button.
![image](https://github.com/user-attachments/assets/0cf1867a-68e7-4d24-b04f-eb682b7a1860)
