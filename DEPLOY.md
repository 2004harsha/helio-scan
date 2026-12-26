# Put it online for free (GitHub Pages)

The `docs/` folder is the finished website. The CNN runs inside the visitor's browser, so there is no server to pay for.

You don't need Python or any training for this. You only need [Git](https://git-scm.com/downloads) and your GitHub account.

## Step 1. Copy the folder

Copy the whole folder to the other laptop, including the hidden `.git` folder.

## Step 2. Push it to GitHub

Open a terminal inside the folder and run these one at a time:

```bash
git remote set-url origin https://github.com/2004harsha/helio-scan.git
```

```bash
git add -A
```

```bash
git commit -m "Rebuild as HelioScan with a browser-based CNN"
```

```bash
git push origin main
```

If a sign-in window opens, sign in to GitHub. If Git asks who you are, run these with your own details, then repeat the commit:

```bash
git config user.name "Your Name"
```

```bash
git config user.email "your-github-email"
```

## Step 3. Turn on the website (only once)

1. Open the repository on GitHub. It must be **public** on a free account.
2. Go to **Settings → Pages**.
3. Set **Source** to **Deploy from a branch**.
4. Set the branch to `main` and the folder to `/docs`, then click **Save**.

## Step 4. Open your link

Wait a few minutes, then open:

<https://2004harsha.github.io/helio-scan/>

**Check it:** open the link and upload a panel photo. You should get a label, a confidence and a heatmap. The first visit downloads about 37 MB, so it is slower than later ones.

## Deploy on Netlify (alternative to GitHub Pages)

`netlify.toml` is already in the repository. It tells Netlify to publish `docs/` with no build command.

1. In Netlify, click **Add new site → Import an existing project**, then choose **GitHub** and pick `2004harsha/helio-scan`.
2. Leave **Build command** empty. Confirm **Publish directory** is `docs`.
3. Click **Deploy site**.

Netlify serves the same browser-only app at the `*.netlify.app` address it gives you (you can rename the site or attach a custom domain under **Site configuration → Domain management**). After you change `web/` or retrain and rebuild `docs/`, commit and push to GitHub and Netlify redeploys automatically.

From a terminal, with [Node.js](https://nodejs.org) installed, you can also deploy without connecting the repository:

```bash
npx netlify-cli deploy --prod --dir=docs
```

## If something goes wrong

| Problem | Fix |
|---|---|
| 404 page | Wait a few more minutes. Then check the folder is set to `/docs`, not `/ (root)` |
| "The model couldn't be loaded" | Check that `docs/model.onnx` (22 MB) and the three files in `docs/ort/` are on GitHub |
| `git push` is rejected because the remote has newer work | Run `git pull --no-rebase origin main`, then push again |
| `git push` asks for a password | GitHub doesn't accept your account password here. Use [GitHub Desktop](https://desktop.github.com), which signs you in through the browser |
| No Pages option | The repository is private. Make it public in **Settings → General** |
| Upload through the GitHub website fails | It limits files to 25 MB, and `models/helioscan.pt2` is 46 MB. Push with git or GitHub Desktop instead |

## Good to know

- Photos and results stay in each visitor's own browser. Nobody sees anyone else's.
- Opening `docs/index.html` by double-clicking does not work, because browsers block it. To try the site on your computer, run `python -m http.server 9000 --directory docs` and open <http://127.0.0.1:9000>.
- After changing `web/` or training a new model, rebuild with `python -m ml.build_site` (needs `requirements-train.txt`), then push again.
- Hugging Face also hosts it free: create a **Static** Space and upload everything inside `docs/`.
