import os
import logging
from pathlib import Path
from telegram import Update
from telegram.ext import Application, MessageHandler, filters, ContextTypes
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from .config import TELEGRAM_TOKEN

# --- Configuration ---
TELEGRAM_BOT_TOKEN = TELEGRAM_TOKEN
GOOGLE_DRIVE_FOLDER_ID = os.getenv("DEFAULT_FOLDER_ID", "")
DOWNLOAD_DIR = "downloaded_files"

# If modifying these SCOPES, delete the file token.pickle.
SCOPES = ['https://www.googleapis.com/auth/drive.file']

# --- Setup Logging ---
logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Google Drive Authentication ---
def authenticate_google_drive():
    """Authenticates and returns the Google Drive service object."""
    creds = None
    token_path = Path('token.pickle')
    creds_path = Path('credentials.json')
    
    if token_path.exists():
        with open(token_path, 'rb') as token:
            creds = Credentials.from_authorized_user_file(token_path, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not creds_path.exists():
                raise FileNotFoundError(
                    "credentials.json not found. Please download it from Google Cloud Console."
                )
            flow = InstalledAppFlow.from_client_secrets_file(creds_path, SCOPES)
            creds = flow.run_local_server(port=0)
            
        with open(token_path, 'wb') as token:
            token.write(creds.to_json())

    return build('drive', 'v3', credentials=creds)

# --- File Upload to Google Drive ---
def upload_to_drive(service, file_path: Path, folder_id: str):
    """Uploads a file to the specified Google Drive folder."""
    file_name = file_path.name
    media = MediaFileUpload(file_path, resumable=True)
    
    file_metadata = {
        'name': file_name,
        'parents': [folder_id]
    }
    
    file = service.files().create(body=file_metadata, media_body=media, fields='id, webViewLink').execute()
    logger.info(f"File uploaded successfully. File ID: {file.get('id')}")
    return file.get('webViewLink')

# --- Telegram Message Handler ---
async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handles documents and photos sent to the bot."""
    # Determine the file to download
    if update.message.document:
        file = await update.message.document.get_file()
        file_name = update.message.document.file_name
    elif update.message.photo:
        # Get the largest available photo
        photo = update.message.photo[-1]
        file = await photo.get_file()
        file_name = f"photo_{update.message.message_id}.jpg"
    else:
        return

    # Create download directory if it doesn't exist
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    file_path = Path(DOWNLOAD_DIR) / file_name

    # Download the file
    await update.message.reply_text(f"📥 Downloading *{file_name}*...", parse_mode='Markdown')
    await file.download_to_drive(file_path)
    await update.message.reply_text("✅ Download complete. Uploading to Google Drive...")

    # Upload the file to Google Drive
    try:
        drive_service = context.bot_data['drive_service']
        folder_id = context.bot_data['folder_id']
        
        drive_link = upload_to_drive(drive_service, file_path, folder_id)
        
        # Clean up local file
        os.remove(file_path)
        
        await update.message.reply_text(
            f"🎉 *File Uploaded Successfully!*\n\n"
            f"📄 *Name:* `{file_name}`\n"
            f"🔗 *Link:* {drive_link}",
            parse_mode='Markdown'
        )
    except Exception as e:
        logger.exception("Error during upload process.")
        await update.message.reply_text(f"❌ An error occurred: {str(e)}")
    finally:
        if file_path.exists():
            os.remove(file_path)


def main():
    """Starts the bot."""
    # Authenticate with Google Drive
    logger.info("Authenticating with Google Drive...")
    drive_service = authenticate_google_drive()
    
    # Create the Telegram Application
    application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    
    # Store Google Drive service and folder ID in bot's data for access in handlers
    application.bot_data['drive_service'] = drive_service
    application.bot_data['folder_id'] = GOOGLE_DRIVE_FOLDER_ID

    # Register message handlers
    application.add_handler(MessageHandler(filters.Document.ALL | filters.PHOTO, handle_document))

    logger.info("Bot is polling for messages...")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == '__main__':
    main()
