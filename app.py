"""Compatibility launcher for the FastAPI application."""
import os
import uvicorn
if __name__=='__main__':
    uvicorn.run('document_assistant.api:app',host='127.0.0.1',port=int(os.getenv('COFFEE_WEB_PORT','8787')))
