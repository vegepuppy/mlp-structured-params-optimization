import markdown2
from weasyprint import HTML
import os
import sys

# 读取Markdown文件
def convert_markdown_to_pdf(md_file_path, pdf_file_path):
    # 读取Markdown文件内容
    with open(md_file_path, 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    # 配置markdown2，启用数学公式支持
    html_content = markdown2.markdown(md_content, extras=[
        'fenced-code-blocks',
        'mathjax',
        'tables',
        'header-ids'
    ])
    
    # 添加MathJax支持
    mathjax_script = '''
    <script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.7/MathJax.js?config=TeX-AMS-MML_HTMLorMML"></script>
    <style>
        body {
            font-family: Times New Roman, serif;
            font-size: 12pt;
            line-height: 1.5;
            margin: 2cm;
        }
        h1, h2, h3, h4, h5, h6 {
            font-weight: bold;
            margin-top: 1.5em;
            margin-bottom: 0.5em;
        }
        h1 {
            font-size: 24pt;
            text-align: center;
            margin-bottom: 1em;
        }
        h2 {
            font-size: 18pt;
            border-bottom: 1px solid #888;
            padding-bottom: 0.3em;
        }
        h3 {
            font-size: 14pt;
        }
        table {
            border-collapse: collapse;
            width: 100%;
            margin: 1em 0;
        }
        th, td {
            border: 1px solid #888;
            padding: 0.5em;
            text-align: left;
        }
        th {
            background-color: #f0f0f0;
        }
        img {
            max-width: 100%;
            height: auto;
            display: block;
            margin: 1em auto;
        }
        .caption {
            text-align: center;
            font-style: italic;
            margin-top: 0.5em;
        }
        code {
            font-family: Courier New, monospace;
            background-color: #f5f5f5;
            padding: 0.2em 0.4em;
            border-radius: 3px;
        }
        pre {
            background-color: #f5f5f5;
            padding: 1em;
            border-radius: 5px;
            overflow-x: auto;
        }
        pre code {
            background-color: transparent;
            padding: 0;
        }
    </style>
    '''
    
    # 组合HTML内容
    full_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>MLP结构化参数优化</title>
        {mathjax_script}
    </head>
    <body>
        {html_content}
    </body>
    </html>
    """
    
    # 使用weasyprint生成PDF
    HTML(string=full_html).write_pdf(pdf_file_path)
    print(f"PDF文件已成功生成：{pdf_file_path}")

# 主函数
if __name__ == "__main__":
    # 默认文件路径
    default_md = "mlp_structured_params_optimization.md"
    default_pdf = "mlp_structured_params_optimization.pdf"
    
    # 检查命令行参数
    if len(sys.argv) > 1:
        md_file = sys.argv[1]
        if len(sys.argv) > 2:
            pdf_file = sys.argv[2]
        else:
            pdf_file = os.path.splitext(md_file)[0] + ".pdf"
    else:
        md_file = default_md
        pdf_file = default_pdf
    
    # 检查Markdown文件是否存在
    if not os.path.exists(md_file):
        print(f"错误：Markdown文件 {md_file} 不存在")
        sys.exit(1)
    
    # 执行转换
    convert_markdown_to_pdf(md_file, pdf_file)
