using AI_Library.Data.NLP;
using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Data.Dataset
{
	public class NLPDataset : Dataset
	{
		public int vocab_size;
		public Vocab vocab;
		public NLPDataset(string path, PathType pathType = PathType.folder)
		{
			vocab = new Vocab();
			loadFromPath(path, pathType);
		}
		private void loadFromPath(string path, PathType pathType)
		{
			switch (pathType)
			{
				case PathType.folder:
					loadVocabFromFolder(path);
					break;
				case PathType.file:
					loadVocabFromFile(path);
					break;
				default:
					throw new Exception($"PathType {pathType} not found in NLPDataset");
			}
		}
		private void loadVocabFromFile(string file_path, bool make_itos = true)
		{
			Debug.Assert(Path.Exists(Path.Combine(Directory.GetCurrentDirectory(), file_path)), $"File {file_path} doesn't exist");
			List<string> words = File.ReadAllLines(file_path, Encoding.Latin1).ToList();
			vocab.AddStoi(words);
			if (make_itos)
			{
				vocab.MakeItos();
				vocab.TransformCurrent(X);
			}
			
		}
		private void loadVocabFromFolder(string folder_path)
		{
			Debug.WriteLine(Directory.GetCurrentDirectory());
			Debug.Assert(Path.Exists(Path.Combine(Directory.GetCurrentDirectory(), folder_path)), $"Folder {folder_path} doesn't exist");
			foreach (string file_path in Directory.GetFiles(folder_path)) loadVocabFromFile(file_path);
		}
		
		public new IEnumerator<List<Value>> GetEnumerator()
		{
			for (int i = 0; i < Count; i++) yield return X[i];
		}
		public new List<Value> this[int index] => X[index];
	}
	public enum PathType
	{
		folder,
		file
	}
}
