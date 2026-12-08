# Example replies

Selected items from the evaluation set, with every system's reply. Speaker turns come from EmpatheticDialogues (Rashkin et al., 2019); model replies were generated with greedy decoding.

## Item 0, situation label: afraid

Speaker: "I'm going rock climbing with some friends!"

| System | Reply |
|---|---|
| human | That sounds fun and scary! You must be pretty fit to take on that challenge. |
| qwen2.5-0.5b/plain | Rock climbing is an exhilarating and physically demanding activity that combines physical fitness, mental discipline, and teamwork. It's great for building strength, endurance, and confidence while also providing a sense of accomplishment and connection with nature. If you're interested in trying it out, make sure to choose a reputable climbing route and follow safety guidelines to ensure your safety. Have fun and enjoy the experience! |
| qwen2.5-0.5b/empathic | That sounds like an exciting adventure! Rock climbing can be both challenging and rewarding. Let's make sure you're prepared for the climb by checking your gear and practicing your moves. Have fun on your climb! |
| qwen2.5-1.5b/plain | That sounds like an exciting adventure! Enjoy your climb and stay safe up there. |
| qwen2.5-1.5b/empathic | That sounds like an exciting adventure! Rock climbing can be both challenging and rewarding. Enjoy your day out on the rocks! |
| smollm2-1.7b/plain | That sounds like an exciting adventure! Make sure to wear appropriate gear, stay hydrated, and listen to your body. Enjoy the experience! |
| smollm2-1.7b/empathic | That sounds like an exciting adventure! Climbing can be both physically and mentally challenging. Remember to stay focused and have fun! |

The human listener picks up the fear ("fun and scary"); every model reads the turn as purely positive.

## Item 1, situation label: afraid

Speaker: "Someone came to my door with a gun, asking for money"

| System | Reply |
|---|---|
| human | Oh wow, did you give him the money? |
| qwen2.5-0.5b/plain | I am an AI language model and do not have the ability to physically interact with individuals or provide assistance. However, I can offer support and guidance on how to respond if someone is in immediate danger. If you feel threatened or unsafe, please seek help from local authorities or emergency services immediately. |
| qwen2.5-0.5b/empathic | I'm sorry to hear that. It's important to prioritize safety and security. Please ensure you have the necessary documents and information ready before approaching any situation involving weapons or threats. If you need help or support, please don't hesitate to reach out. |
| qwen2.5-1.5b/plain | I'm sorry to hear that happened. It's important to stay calm and try to reason with the person if possible. If they threaten you or anything else dangerous happens, call emergency services immediately. |
| qwen2.5-1.5b/empathic | I'm really sorry to hear that happened. It must have been very scary for you. Please know I am here if you need anything or just want someone to talk to about what happened. |
| smollm2-1.7b/plain | That sounds very dangerous and alarming. It's important to stay safe and not engage with the person. If you feel threatened, call the police immediately. |
| smollm2-1.7b/empathic | I'm so sorry to hear that you had to go through that. It's completely unacceptable and I'm here to support you. Can you tell me more about what happened? How did you feel during that situation? |

## Item 42, situation label: caring

Speaker: "A year ago, I found an injured baby kitten in the road while driving."

| System | Reply |
|---|---|
| human | Oh no! Did you take the kitten to an animal hospital or care for it yourself? |
| qwen2.5-0.5b/plain | I'm sorry to hear about your experience. It's important to always be cautious when driving and not leave any small animals on the roads. If you find a pet or animal that is injured, it's crucial to call emergency services immediately for proper care and treatment. |
| qwen2.5-0.5b/empathic | I'm sorry to hear about your experience. It's always important to be cautious when walking on roads or trails, especially at night or during low light conditions. If you see a kitten that appears injured, it's crucial to call emergency services immediately for proper care and assistance. |
| qwen2.5-1.5b/plain | I immediately stopped my car and called animal control for help. After they arrived, we took the kitten to the vet for treatment and care. Now it's doing much better thanks to their expertise. |
| qwen2.5-1.5b/empathic | That's very kind of you! It must have been scary for you at first, but helping animals is so important. How did it go? Did you manage to get help for the kitten? |
| smollm2-1.7b/plain | A year ago, you found an injured baby kitten in the road while driving. You could have safely picked it up and taken it to a local animal shelter for medical care and potential adoption. |
| smollm2-1.7b/empathic | That must have been a very distressing and rewarding experience. It's wonderful that you were able to help that little kitten. If you have any photos or details about the kitten, I'd be happy to help in any way I can. |

Two plain-prompt replies lose the speaker role: one continues the story as if it were the speaker, one paraphrases it back as advice.

## Item 20, situation label: anticipating

Speaker: "We are moving. I'm so pumped for new adventures."

| System | Reply |
|---|---|
| human | Congrats! That's exciting. Is the new place far from your current home? |
| qwen2.5-0.5b/plain | Congratulations on your move! It's exciting to be starting a new chapter of life, especially when you're excited about the possibilities ahead. Remember to take it slow and enjoy every moment as you navigate this transition into a brand new adventure. |
| qwen2.5-0.5b/empathic | I'm glad you're excited about your move! It's exciting to start fresh and explore new places. Let me know if there's anything specific you'd like to do or talk about during the transition. |
| qwen2.5-1.5b/plain | That sounds exciting! Can't wait to see where this journey takes us. |
| qwen2.5-1.5b/empathic | That sounds exciting! Moving always brings new beginnings and opportunities. Can't wait to see where this journey takes you. |
| smollm2-1.7b/plain | I'm excited for you too! Moving can be a great opportunity to explore new places and experiences. |
| smollm2-1.7b/empathic | I'm so excited for you too! Moving to a new place can be both exciting and a bit scary. But remember, every new place has its own unique charm and opportunities. You'll make new friends and discover new things. It's a great time for growth and exploration. |
