import markdown
from weasyprint import HTML
import os
import sys

# 读取Markdown文件
def convert_markdown_to_pdf(md_file_path, pdf_file_path):
    # 读取Markdown文件内容
    with open(md_file_path, 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    # 使用基本的Markdown转换
    html_content = markdown.markdown(md_content, extensions=[
        'fenced_code',
        'tables',
        'toc',
        'codehilite'
    ])
    
    # 简单的HTML模板 - 使用字符串拼接避免format冲突
    html_start = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>MLP结构化参数优化</title>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.7/MathJax.js?config=TeX-AMS-MML_HTMLorMML"></script>
        <style>
            body {
                font-family: Arial, sans-serif;
                font-size: 12pt;
                line-height: 1.5;
                margin: 1.5cm;
            }
            h1, h2, h3, h4, h5, h6 {
                font-weight: bold;
                margin-top: 1.2em;
                margin-bottom: 0.6em;
            }
            h1 {
                font-size: 20pt;
                text-align: center;
                margin-bottom: 1em;
            }
            h2 {
                font-size: 16pt;
                border-bottom: 1px solid #ccc;
                padding-bottom: 0.2em;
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
                background-color: #f5f5f5;
            }
            img {
                max-width: 100%;
                height: auto;
                display: block;
                margin: 1em auto;
            }
            pre {
                background-color: #f8f8f8;
                padding: 1em;
                border: 1px solid #eee;
                overflow-x: auto;
            }
            code {
                font-family: monospace;
            }
        </style>
    </head>
    <body>
    """
    
    html_end = """
    </body>
    </html>
    """
    
    # 使用字符串拼接构建完整HTML
    full_html = html_start + html_content + html_end
    
    # 使用weasyprint生成PDF，简化配置以避免Pango问题
    try:
        HTML(string=full_html).write_pdf(pdf_file_path)
        print(f"PDF文件已成功生成：{pdf_file_path}")
        return True
    except Exception as e:
        print(f"生成PDF时出错：{e}")
        print("尝试保存HTML文件供手动转换...")
        # 保存HTML文件以便手动转换
        html_file_path = os.path.splitext(pdf_file_path)[0] + ".html"
        with open(html_file_path, 'w', encoding='utf-8') as f:
            f.write(full_html)
        print(f"HTML文件已保存：{html_file_path}")
        print("请使用浏览器打开该HTML文件，然后选择'打印' -> '另存为PDF'来生成PDF文件。")
        return False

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
