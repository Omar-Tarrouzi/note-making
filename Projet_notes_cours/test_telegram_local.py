import asyncio
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters
import sys
import os
from dotenv import load_dotenv

# Charger le .env
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# Petit bot de test simplifié
TOKEN = os.getenv("TELEGRAM_TOKEN")

async def start(update: Update, context):
    await update.message.reply_text("Bot de test actif ! Envoie /test")

async def test(update: Update, context):
    await update.message.reply_text("Test réussi ! Le bot répond.")

if __name__ == "__main__":
    print("🚀 Démarrage du bot de test...")
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("test", test))
    
    print("✅ Bot prêt ! Va sur Telegram et envoie /test")
    app.run_polling()