# monovideo3d

Monovideo3d reconstructs a 3D scene from a single video using COLMAP. Upload a video to create a sparse or dense reconstruction, then view the finished model in your browser.

## Project structure

```text
app/                    Application and reconstruction pipeline
static/                 Web interface
data/                   Local reconstruction files
infra/                  AWS infrastructure configuration
tests/                  Application tests
docker-compose.yaml     Application services
Dockerfile.api          API container
Dockerfile.worker       Reconstruction worker container
.env.example            Configuration template
```

## Requirements

- Docker and Docker Compose
- An NVIDIA GPU with drivers and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- An AWS S3 bucket with versioning enabled and a DynamoDB table with a string `job_id` partition key
- AWS credentials with `s3:GetObject` and `s3:PutObject` permissions for the bucket, and `dynamodb:PutItem` and `dynamodb:Scan` permissions for the table

## Setup

Copy `.env.example` to `.env` and set the AWS credentials, region, S3 bucket, and DynamoDB table name:

```bash
cp .env.example .env
```

Start the application:

```bash
docker compose up --build
```

## Usage

1. Open [http://localhost:8000](http://localhost:8000) and upload a video.
2. Open [Reconstructions](http://localhost:8000/reconstructions) to view completed models. Refresh the page to check progress.
3. For a completed sparse reconstruction, select **Make dense** to create a dense model from it.

Uploaded videos and job metadata are stored in S3 and DynamoDB. Local reconstruction files are kept in the `data` directory.
