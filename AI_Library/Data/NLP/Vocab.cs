using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Data.NLP
{
	public class Vocab
	{
		public int vocab_size => stoi.Count;
		public Dictionary<string, int> stoi;
		public Dictionary<int, string> itos;
		public string START_TOKEN = "<SOS>";
		public string END_TOKEN = "<EOS>";
		public string UNKWNOWN_TOKEN = "<UNK>";

        private List<string> sentences;
		public Vocab()
		{
			stoi = new Dictionary<string, int>();
			itos = new Dictionary<int, string>();
			addExtraTokens();
		}
		public Vocab(List<string> _sentences)
		{
			SetWords(_sentences);
			stoi = new Dictionary<string, int>();
			itos = new Dictionary<int, string>();
			addExtraTokens();
		}
		public void SetWords(List<string> _sentences)
		{
			sentences = _sentences;
		}
		public void AddStoi()
		{
			foreach (string sentence in sentences)
			{
				string[] words = sentence.Split(' ');
				foreach (string word in words) if (!stoi.ContainsKey(word)) stoi[word] = vocab_size;
			}
			
		}
		public void AddStoi(List<string> _sentences)
		{
			SetWords(_sentences);
			AddStoi();
		}
		public void MakeItos()
		{
			itos = new Dictionary<int, string>(stoi.Count);
			foreach (KeyValuePair<string, int> item in stoi) itos[item.Value] = item.Key;
		}
		private void addExtraTokens()
		{
			stoi.Add(START_TOKEN, 0);
			stoi.Add(END_TOKEN, 1);
			stoi.Add(UNKWNOWN_TOKEN, 2);
		}
		public List<Value> Transform(string input_sentence)
		{
			string[] data = $"{START_TOKEN} {input_sentence} {UNKWNOWN_TOKEN}".Split(" ");
			List<Value> output = new List<Value>(data.Length);
			foreach (string word in data) output.Add(stoi.GetValueOrDefault(word, stoi[UNKWNOWN_TOKEN]));
			return output;
		}
		public void TransformCurrent(List<List<Value>> X, bool clear_after = true)
		{
			foreach (string sentence in sentences) X.Add(Transform(sentence));
			if(clear_after) sentences.Clear();
		}
	}
}
