"""Packaging configuration for the Multi-Modal Chatbot."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="multimodal-chatbot",
    version="1.0.0",
    description="A chatbot that understands text and images together.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Your Name",
    license="MIT",
    packages=find_packages(exclude=["tests", "examples"]),
    include_package_data=True,
    python_requires=">=3.9",
    install_requires=[
        "nltk>=3.8.1",
        "spacy>=3.7.0",
        "tensorflow>=2.13.0",
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "flask>=3.0.0",
    ],
    entry_points={
        "console_scripts": [
            "multimodal-chatbot=cli:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
