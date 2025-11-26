from openai import OpenAI, AuthenticationError, APIConnectionError

# Replace with your actual API key
api_key = "sk-proj-" 

client = OpenAI(api_key=api_key)

try:
    print("Sending request to OpenAI...")
    
    # Create a simple request to the cheapest model
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "user", "content": "Is this API key working?"}
        ]
    )
    
    print("\n✅ Success! The API key is valid.")
    print(f"Response: {response.choices[0].message.content}")

except AuthenticationError:
    print("\n❌ Error: Authentication Failed. Your API key is incorrect or inactive.")
except APIConnectionError:
    print("\n❌ Error: Could not connect. Check your internet settings.")
except Exception as e:
    print(f"\n❌ An error occurred: {e}")