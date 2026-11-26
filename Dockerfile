FROM node:24-alpine

WORKDIR /app

COPY package.json tsconfig.json ./
COPY src ./src
COPY demo-corpus ./demo-corpus

RUN mkdir -p /data

ENV SIFTLINE_HOST=0.0.0.0 \
    SIFTLINE_PORT=8787 \
    SIFTLINE_DB_PATH=/data/siftline.db

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:8787/health').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"

CMD ["node", "src/cli/main.ts", "serve", "--host", "0.0.0.0", "--port", "8787", "--db", "/data/siftline.db"]
