# Collect all Fox News / NBC News article links between two date.

# The earlier datasets used earlier versions of this script:
# the newest links only (M1), and a limit of links per month (M2 to M5).
# For M7, START_MONTH was "2018-01".

import csv
import os
import re
import time
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

SITES = ["https://www.nbcnews.com", "https://www.foxnews.com"]

# First and last month to collect
START_MONTH = "2020-01"
END_MONTH = "2026-12"

# Wait time before each request (seconds)
DELAY = 1.5

USER_AGENT = "CIS5190-course-project-scraper/1.0"

# Pages that are not news articles
# NBC: video, author, slideshow
# Fox: category, person
SKIP_PATHS = ["/video/", "/author/", "/slideshow/", "/category/", "/person/"]

# Output file has two columns: url, month
OUTPUT_CSV = "extra_train_full_2020_2026.csv"
TRAIN_CSV = "../data/url_train.csv"


def get_page(url):
    # wait before each request
    time.sleep(DELAY)
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20)
    if response.status_code != 200:
        print("skip", response.status_code, url)
        return None
    return response.text


def read_links(csv_path):
    # get all links in the url column of a csv file
    link_set = set()
    if os.path.isfile(csv_path):
        with open(csv_path, "r") as f:
            for row in csv.DictReader(f):
                link_set.add(row["url"].strip())
    return link_set


def is_good_link(link, home, robot):
    parsed = urlparse(link)

    # only keep the main website
    if parsed.netloc != urlparse(home).netloc:
        return False

    # only keep the pages allowed by robots.txt
    if not robot.can_fetch("*", link):
        return False

    for skip in SKIP_PATHS:
        if parsed.path.startswith(skip):
            return False

    # NBC election result page, not news
    if "-elections/" in parsed.path:
        return False

    # "/politics/some-headline" -> 2 parts
    part_list = []
    for part in parsed.path.split("/"):
        if part != "":
            part_list.append(part)

    # home page and section pages have less than 2 parts
    return len(part_list) >= 2


def month_in_name(sitemap_url):
    # NBC sitemap files are named by month
    # ".../sitemap-2026-12-article.xml" -> "2026-12"
    match = re.search(r"sitemap-(\d{4}-\d{2})", sitemap_url)
    if match:
        return match.group(1)
    return ""


def get_month(url_tag, sitemap_url):
    month = month_in_name(sitemap_url)
    if month != "":
        return month

    # Fox sitemap has no month in the name, use the date next to the link
    # <lastmod>2026-11-28T10:00:00Z</lastmod> -> "2026-11"
    date = url_tag.find("lastmod")
    if date is None:
        date = url_tag.find("news:publication_date")
    if date is None:
        return ""
    return date.get_text(strip=True)[:7]


def collect_site(home, seen_links, writer, f):
    # robots.txt has the allowed pages and the sitemap links
    robot = RobotFileParser()
    robots_txt = get_page(home + "/robots.txt")
    # without robots.txt we do not know which pages are allowed
    if robots_txt is None:
        print("cannot read robots.txt, skip", home)
        return
    robot.parse(robots_txt.splitlines())

    # read the news sitemaps first (newest articles), then the archive
    news_list = []
    archive_list = []
    for url in robot.site_maps():
        if url.endswith("news"):
            news_list.append(url)
        elif "index" in url or url == home + "/sitemap.xml":
            archive_list.append(url)
    sitemap_queue = news_list + archive_list

    link_count = 0
    while len(sitemap_queue) > 0:
        sitemap_url = sitemap_queue.pop(0)
        xml_text = get_page(sitemap_url)
        if xml_text is None:
            continue
        soup = BeautifulSoup(xml_text, "html.parser")

        # <sitemap> is a link to another sitemap file
        for sitemap_tag in soup.find_all("sitemap"):
            child = sitemap_tag.find("loc").get_text(strip=True)
            if "video" in child:
                continue
            # skip the sitemap files outside of our months
            month = month_in_name(child)
            if month != "" and (month < START_MONTH or month > END_MONTH):
                continue
            sitemap_queue.append(child)

        # <url> is a link to an article
        for url_tag in soup.find_all("url"):
            link = url_tag.find("loc").get_text(strip=True)
            month = get_month(url_tag, sitemap_url)

            # drop the link if it has no date or the date is outside of our months
            if month < START_MONTH or month > END_MONTH:
                continue
            # drop duplicate links
            if link in seen_links:
                continue
            if not is_good_link(link, home, robot):
                continue

            seen_links.add(link)
            writer.writerow([link, month])
            link_count += 1

        # save after each sitemap
        f.flush()
        print(home, link_count, "links |", sitemap_url)


def main():
    # links we already have: url_train.csv and earlier runs of this script
    seen_links = read_links(TRAIN_CSV) | read_links(OUTPUT_CSV)

    new_file = not os.path.isfile(OUTPUT_CSV)
    with open(OUTPUT_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["url", "month"])
        for home in SITES:
            collect_site(home, seen_links, writer, f)

    # Summary: count the links of each website in the output file
    fox_count = 0
    nbc_count = 0
    for link in read_links(OUTPUT_CSV):
        if "foxnews.com" in link:
            fox_count += 1
        elif "nbcnews.com" in link:
            nbc_count += 1
    print("Fox News:", fox_count, "| NBC News:", nbc_count, "| Total:", fox_count + nbc_count)


if __name__ == "__main__":
    main()
