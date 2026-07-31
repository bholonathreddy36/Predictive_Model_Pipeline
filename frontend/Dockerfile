# Multi-stage Dockerfile for React Vite Frontend
# Stage 1: Build React static bundle
FROM node:18-alpine AS build

WORKDIR /app

# Install npm dependencies
COPY package*.json ./
RUN npm ci

# Copy source files and build production static bundle
COPY . .
RUN npm run build

# Stage 2: Serve with high-performance Nginx web server
FROM nginx:alpine

# Copy built production assets to Nginx html directory
COPY --from=build /app/dist /usr/share/nginx/html

# Expose HTTP port
EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
