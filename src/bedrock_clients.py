import os, boto3
from dotenv import load_dotenv

load_dotenv()
REGION  = os.getenv("AWS_REGION", "us-east-1")
PROFILE = os.getenv("AWS_PROFILE")

session = boto3.Session(profile_name=PROFILE) if PROFILE else boto3.Session()

s3 = session.client("s3", region_name=REGION)
bedrock_runtime = session.client("bedrock-runtime", region_name=REGION)
