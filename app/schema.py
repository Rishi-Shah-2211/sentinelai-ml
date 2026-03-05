from pydantic import BaseModel

class Activity(BaseModel):
    userId: str
    loginHour: int
    filesAccessed: int
    downloads: int
    usbInserted: int
    failedLogins: int