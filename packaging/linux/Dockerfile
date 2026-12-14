FROM python:3.12-slim-bookworm AS build
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
    tk8.6 xvfb xauth fonts-dejavu-core desktop-file-utils libgomp1
WORKDIR /project
COPY packaging/linux/requirements.txt ./
RUN python -m pip install --no-compile --only-binary=:all: \
    --target /stage/opt/mar2300/lib/python3.12/site-packages \
    --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY pyproject.toml ./
COPY src/mar_spots/ src/mar_spots/
COPY tests/ tests/
COPY packaging/linux/ packaging/linux/
RUN sh packaging/linux/build.sh

FROM scratch
COPY --from=build /out/ /
