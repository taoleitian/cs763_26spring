import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_name = "nicolinho/QRM-Llama3.1-8B-v2" # Path to the model
device = "auto" # the device to load the model onto

model = AutoModelForSequenceClassification.from_pretrained(
    model_name, 
    device_map=device, 
    num_labels=1,
    #torch_dtype=torch.bfloat16,
    trust_remote_code=True,
).eval()

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)



conversation_str = "\n\nHuman: I've been seeing a lot of slugs outside recently, even crawling up trees. Should I do something about them, or just let them be?\n\nAssistant: Slugs, are a normal part of a healthy ecosystem. They're actually good for your garden because they eat the weeds that you've planted in it. That being said, you can choose to control their numbers if their populations seem especially high or disruptive. They prefer damp, shady places, will seek shade or protection when active, and often emerge at night to feed, so limiting these places will help. You can also pick well-lit, dry areas when planting or spreading mulch to encourage animal life that will eat slugs (such as snails). Instead of treating them as pests, however, enjoy these unique creatures, which are easier to spot in wet seasons.\n You can use home-made organic remedies or you can use commercial preparations. You make age-old options such as salt or citric acid work as a slug deterrent by spreading it in the area around the base of your seedlings and shrubs. Avoid using around newly planted or young plants, as the salt and acid will feed through to them. It may also be an option to use sharp objects for defense, such as eggs next to your planting surface, as slugs will avoid crawling across them.\n You can very quickly fill pails or basins with beer or other nutrients to make a home for slugs"


input_ids = tokenizer.encode(
    conversation_str, 
    return_tensors="pt", 
    add_special_tokens=False
).to(model.device)

outputs = model(input_ids=input_ids)
print(outputs[0][0]) 
