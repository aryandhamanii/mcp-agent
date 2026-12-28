# Campus Mess Feedback API Notes
- Service runs on port 8000 behind reverse proxy.
- Cache backend: Redis at host `redis-internal`, port `6379`, TTL 300 seconds.
- Request rate limit: 60 req/min per student ID.
- Known risk: startup does not retry Redis if the container boots late.
