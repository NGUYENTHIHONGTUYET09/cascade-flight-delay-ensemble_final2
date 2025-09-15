#!/bin/bash
echo "=== COMPILING LATEX2.TEX ==="
echo "Current directory: $(pwd)"
echo "LaTeX files:"
ls -la *.tex

echo -e "\n=== CHECKING IMAGES ==="
ls -la outputs2/*.png

echo -e "\n=== COMPILING PDF ==="
pdflatex -interaction=nonstopmode latex2.tex

echo -e "\n=== COMPILATION RESULT ==="
if [ -f "latex2.pdf" ]; then
    echo "✅ PDF created successfully!"
    ls -la latex2.pdf
else
    echo "❌ PDF creation failed"
    echo "Check .log file for errors:"
    tail -20 latex2.log 2>/dev/null || echo "No log file found"
fi
