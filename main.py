from model import detect
from PIL import Image
import telebot 
import os
from dotenv import load_dotenv

load_dotenv()  # reads variables from a .env file and sets them in os.environ

TOKEN = os.environ['TOKEN']
bot = telebot.TeleBot(TOKEN)

@bot.message_handler(commands=["start"])
def say_hello(message):
    bot.reply_to(message,"Привет я телеграмм бот ")


@bot.message_handler(content_types=['photo'])
def photo(message):
    file_info = bot.get_file(message.photo[-1].file_id)
    file_name = file_info.file_path.split('/')[-1] 
    downloaded_file = bot.download_file(file_info.file_path)
    with open(file_name, 'wb') as new_file:
        new_file.write(downloaded_file)

    image = Image.open(file_name)

    label,score=detect(image,"keras_model.h5","labels.txt")
    if label == ("lici"):
        bot.reply_to(message,f"на этой картинке лисички с вероятностью {score}")
    if label == ("belie"):
        bot.reply_to(message,f"на этой картинке белые грибы с вероятностью {score}")
    if label == ("myx"):
        bot.reply_to(message,f"на этой картинке мухоморы с вероятностью {score}")
        


bot.infinity_polling()

