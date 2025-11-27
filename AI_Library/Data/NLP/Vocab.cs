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
			stoi.Add("<SOS>", 0);
			stoi.Add("<EOS>", 1);
			stoi.Add("<UNKOWN>", 2);
		}
		public List<Value> Transform(string input_sentence)
		{
			string[] data = ("<SOS> " + input_sentence + " <EOS>").Split(" ");
			List<Value> output = new List<Value>(data.Length);
			foreach (string word in data) output.Add(stoi.GetValueOrDefault(word, stoi["<UNKOWN>"]));
			return output;
		}
		public void TransformCurrent(List<List<Value>> X, bool clear_after = true)
		{
			foreach (string sentence in sentences) X.Add(Transform(sentence));
			if(clear_after) sentences.Clear();
		}
	}
}
