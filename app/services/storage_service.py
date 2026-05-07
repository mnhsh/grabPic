import httpx
from fastapi import UploadFile
import os

class StorageService:
    def __init__(self):
        self.supabase_url = os.getenv("SUPABASE_URL")
        self.supabase_key = os.getenv("SUPABASE_SERVICE_KEY")
        self.bucket_name = os.getenv("SUPABASE_BUCKET")
    
    async def upload_file(self, file: UploadFile) -> str:
        destination_path = f"uploads/{file.filename}"
        url = f"{self.supabase_url}/storage/v1/object/{self.bucket_name}/{destination_path}"
        
        headers = {
            "Authorization": f"Bearer {self.supabase_key}",
            "Content-Type": file.content_type,
        }

        async with httpx.AsyncClient() as client:
            async def file_generator():
                while chunk := await file.read(1024 * 64):
                    yield chunk

            response = await client.post(
                url,
                headers=headers,
                content=file_generator()
            )
            
            await file.close()

            if response.status_code != 200:
                raise Exception(f"Upload failed: {response.text}")

        return destination_path

