import uvicorn

if __name__ == "__main__":
    print("🌐 Lancement de l'API (anciennement Bot Telegram) pour n8n...")
    uvicorn.run("src.bot_telegram:app", host="0.0.0.0", port=8000, reload=False)

